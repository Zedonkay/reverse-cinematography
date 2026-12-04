"""Evaluate pretrained FaceOLAT direction models on matched, held-out BecomingLit frames."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.becominglit import camera_geometry
from reverse_cinematography.io import file_hash, read_json, srgb_to_linear, write_json
from reverse_cinematography.sphere import AXES, angles, angular, unit
from scripts import faceolat_lighting as lighting
from scripts.becominglit_transfer_assets import LAMPS, ROOT
from scripts.faceolat_basis import SIZE, crop, expanded_box, letterbox, sample_pixels
from scripts.faceolat_compute import gpu_lane
from scripts.faceolat_recover import EYES, fit_eye

MOTION_PX = 3.
PHASE_DETECTION = .35
APERTURE = .54
FRONTAL_OFFSET = .18
MIN_RAYS = 250
PER_LAMP = 2


def capture_path(root, take, frame):
    return (root/take['person']/'sequences'/take['sequence']/'images'/f'cam_{take["camera"]}'/f'frame_{frame:06d}.avif')


def native(path, size):
    with Image.open(path) as source:
        if source.size != tuple(size):
            raise ValueError('Input image differs from the calibrated raster')
        return np.asarray(source.convert('RGB'))


def detect(rgb, mesh):
    h, w = rgb.shape[:2]
    scale = min(1., 1024/max(h, w))
    proxy = cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    result = mesh.process(proxy).multi_face_landmarks
    if not result:
        raise ValueError('No tracked face')
    points = np.asarray([(p.x*w,p.y*h) for p in result[0].landmark])
    eyes = sorted(EYES, key=lambda eye: points[eye[0],0])
    centers = np.asarray([points[key] for key, _ in eyes])
    between = centers[1]-centers[0]
    if not np.isfinite(points).all() or np.linalg.norm(between) < 40:
        raise ValueError('Invalid bilateral landmarks')
    asymmetry = abs(float((points[1]-centers.mean(0))@between/(between@between)))
    vertical = unit(np.array([-between[1], between[0]]))
    radii = [np.median(np.linalg.norm(points[key+1:key+5]-points[key],axis=1)) for key,_ in eyes]
    apertures = [float(np.ptp(points[list(lid)]@vertical)/(2*r)) for (_,lid),r in zip(eyes,radii,strict=True)]
    return points, eyes, asymmetry, apertures


def phase_shift(first, second, box):
    def intensity(image):
        return cv2.cvtColor(crop(image,box),cv2.COLOR_RGB2GRAY).astype(np.float32)

    a,b = intensity(first),intensity(second)
    window = cv2.createHanningWindow(a.shape[::-1],cv2.CV_32F)
    shift, strength = cv2.phaseCorrelate(a,b,window)
    return np.asarray(shift), float(strength)


def qualify_take(root, take, mesh, segment):
    folder = root/take['person']
    cal = read_json(folder/'calibration/camera_calibration.json')
    K, _ = camera_geometry(cal,take['camera'])
    oval = sorted({i for edge in mp.solutions.face_mesh.FACEMESH_FACE_OVAL for i in edge})

    @lru_cache(maxsize=4)
    def tracking(frame):
        rgb = native(capture_path(root,take,frame),take['size'])
        return rgb, detect(rgb,mesh)

    scores, rejections = [], []
    for record in take['candidates']:
        before, after = record['tracking']
        try:
            first, (points, sides, yaw, aperture) = tracking(before)
            last, (_, _, final_yaw, final_aperture) = tracking(after)
            if max(yaw, final_yaw) > FRONTAL_OFFSET:
                raise ValueError('The face turned away')
            openness = min(*aperture, *final_aperture)
            if openness < APERTURE:
                raise ValueError('An eyelid obscures the iris')
            box = expanded_box(points[oval],.10,take['size'])
            side_boxes = [expanded_box(points[list(lid)],.55,take['size']) for _, lid in sides]
            motions = [phase_shift(first,last,b) for b in side_boxes]
            if any(not np.isfinite(shift).all() or strength<PHASE_DETECTION or
                   np.linalg.norm(shift)>MOTION_PX for shift,strength in motions):
                raise ValueError('Native eye motion exceeded the tracking gate')
            t = (record['frame']-before)/(after-before)
            measurements = []
            for side,(shift, strength) in zip(sides,motions,strict=True):
                view,pixels,fit = fit_eye(first,points,*side,K,np.zeros(5),segment,True)
                if len(pixels)<MIN_RAYS:
                    raise ValueError('Insufficient native corneal pixels')
                offset = t*shift
                center = view.center + np.r_[offset / np.diag(K)[:2] * view.center[2],0.]
                measurements.append({'center_mm': center.tolist(), 'outward': view.outward.tolist(),
                    'pixels': pixels.tolist(), 'offset': offset.tolist(), 'fit': fit,
                    'tracking_motion_px': float(np.linalg.norm(shift)), 'tracking_response': strength})
            portrait_shift,_ = phase_shift(first,last,box)
            oval_for_frame = np.rint(box+t*portrait_shift).astype(int)
            oval_for_frame = np.clip(oval_for_frame,0,take['size'])
            if not np.all(oval_for_frame[1]>oval_for_frame[0]):
                raise ValueError('The face crop has invalid bounds')
            quality = {'minimum_eye_opening': openness, 'nose_offset': max(yaw,final_yaw),
                       'maximum_eye_motion_px': max(e['tracking_motion_px'] for e in measurements)}
            scores.append({**record, 'quality': quality, 'portrait': oval_for_frame.tolist(), 'eyes':measurements})
        except (ValueError,RuntimeError,cv2.error) as exc:
            rejections.append({**record,'reason':str(exc)})
    selected = []
    for lamp in LAMPS:
        choices = [r for r in scores if r['lamp']==lamp]
        if not choices:
            return [], rejections
        selected.extend(sorted(choices,key=lambda r:(-r['quality']['minimum_eye_opening'],
                        r['quality']['maximum_eye_motion_px'],r['frame']))[:PER_LAMP])
    return sorted(selected,key=lambda r:r['frame']),rejections


@torch.inference_mode()
def qualify(root):
    sys.path.insert(0,str(Path('work/real-data-pilot').resolve()))
    from split_limbus_models import load_ellseg

    source = {}
    for roster in sorted(root.glob('tracking-*.json')):
        source.update(read_json(roster)['takes'])
    if not source:
        raise ValueError('Tracking frames are required before qualification')
    eyewear = root/'eyewear-screen.json'
    eyewear_exclusions = read_json(eyewear)['excluded'] if eyewear.is_file() else {}
    included, rejected, screening = {}, {}, {}
    with gpu_lane(), mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,max_num_faces=1) as mesh:
        segment = load_ellseg()
        for person,take in source.items():
            if person in eyewear_exclusions:
                screening[person]={'excluded':eyewear_exclusions[person]}
                continue
            rows, rejected[person] = qualify_take(root,take,mesh,segment)
            if rows:
                included[person]={**{k:take[k] for k in ('person','sequence','camera','size')},'exposures':rows}
            screening[person]={'examined':len(take['candidates']), 'selected':len(rows)}
            print(person,screening[person],flush=True)
    write_json(root/'qualification.json',{'criteria':{'tracking_motion_px':MOTION_PX,'phase_response':PHASE_DETECTION,
               'minimum_aperture_fraction':APERTURE,'frontal_nose_offset':FRONTAL_OFFSET,'minimum_native_rays':MIN_RAYS},
               'screened':screening,'included':included,'excluded_frames':rejected})


def model_inputs(rgb, row, K, ccm, *, camera_space=False):
    # The BecomingLit loader linearizes RGB before applying the released camera color matrix.
    lut = srgb_to_linear(np.linspace(0.,1.,256,dtype=np.float32))
    def linear(values):
        return np.clip(lut[values]@ccm.T,0,1).astype(np.float32)

    portrait = letterbox(linear(crop(rgb,np.asarray(row['portrait']))))
    charts, centers, native_counts = [portrait], [], []
    for eye in row['eyes']:
        raw = np.asarray(eye['pixels'])
        offset = np.asarray(eye['offset'])
        center = np.asarray(eye['center_mm'])
        view = stereo.trace(raw+offset,K,center,np.asarray(eye['outward']))
        if len(view.indices)<MIN_RAYS:
            raise ValueError('Tracking warp left insufficient native rays')
        pixels = raw[view.indices]
        values = linear(sample_pixels(rgb, pixels, offset))
        if camera_space:
            x, y = (pixels - pixels.min(axis=0)).T
            lens = np.zeros((y.max() + 1, x.max() + 1, 3), np.float32)
            lens[y, x] = values
            charts.append(letterbox(lens))
        else:
            coordinates = stereo.spherical_coordinates(view.directions*AXES)
            project, _ = stereo.raster_weights(coordinates,(SIZE,SIZE),(np.pi,np.pi/2),wrap=True)
            charts.append((project@values).reshape(SIZE,SIZE,3))
        centers.append(center)
        native_counts.append(len(values))
    rgb = torch.from_numpy(np.stack(charts)).cuda()[:,None]
    exposure = .78/max(.05,float(np.quantile(portrait[::4,::4],.995)))
    normalized = lighting.normalize(lighting.display_rgb(rgb,np.full(len(charts),exposure,np.float32)))[:,0]
    return normalized, np.mean(centers,axis=0), native_counts


def checkpoints():
    for experiment in ('training-full','training-v1'):
        for regime,phase in (('frozen','base'),('scratch','scratch')):
            root = Path('work/faceolat')/experiment/'direct/runs'/regime
            candidates = {name: root/name/f'best-{phase}.pt' for name in lighting.STANDALONE_ARMS}
            modes = {name: path for name, path in candidates.items()
                     if path.is_file() and (path.parent/'test-report.json').is_file()}
            if {'portrait', 'combined'} <= modes.keys():
                yield f'{experiment}/{regime}', regime, modes


def summary(rows, pairs):
    output = {}
    for pair in pairs:
        people = defaultdict(list)
        modes = tuple(rows[0]['models'][pair])
        for row in rows:
            estimates = row['models'][pair]
            if estimates.keys() != set(modes):
                raise ValueError(f'Inconsistent input arms across held-out exposures for {pair}')
            people[row['person']].append([estimates[mode]['error_deg'] for mode in modes])
        per_subject={p:np.mean(v,axis=0) for p,v in people.items()}
        values=np.stack(list(per_subject.values()))
        gains = {mode: values[:, modes.index('portrait')] - values[:, i]
                 for i, mode in enumerate(modes) if mode != 'portrait'}
        per_shot=np.concatenate([v for v in people.values()])
        output[pair]={'people':len(people),'exposures':len(rows),
               'subject_weighted_mean_deg':dict(zip(modes, values.mean(0).tolist(), strict=True)),
               'pooled_median_deg':dict(zip(modes, np.median(per_shot, axis=0).tolist(), strict=True)),
               'mean_paired_gain_deg':float(gains['combined'].mean()),
               'people_improved':int((gains['combined'] > 0).sum()),
               'paired_against_portrait':{mode: {'mean_gain_deg': float(delta.mean()),
                                                'people_improved': int((delta > 0).sum())}
                                          for mode, delta in gains.items()},
               'per_person':{p:{**{f'{mode}_deg': float(x) for mode, x in zip(modes, v, strict=True)},
                                'exposures':len(people[p])}
                             for p,v in per_subject.items()}}
    return output


def plot_comparison(result, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    entries = result['per_person']
    styles = {'portrait': ('Portrait only', '#2d4f86', 'o'),
              'eyes': ('Reconstructed eyes only', '#186c65', 's'),
              'combined': ('Portrait + eyes', '#b94d36', 'D')}
    series = {k: [p[f'{k}_deg'] for p in entries.values()]
              for k in styles if k in result['subject_weighted_mean_deg']}
    people = list(entries)
    height = max(3.6, .57*len(people)+1.8)
    fig, ax = plt.subplots(figsize=(8.4,height))
    y = np.arange(len(people))
    ax.hlines(y, np.min(list(series.values()), axis=0), np.max(list(series.values()), axis=0),
              colors='#a7b2bb', linewidth=2, zorder=1)
    for mode, scores in series.items():
        label, color, marker = styles[mode]
        ax.scatter(scores, y, color=color, s=62, marker=marker, label=label, zorder=2)
    ax.set_yticks(y, [f'{p}  ({entries[p]["exposures"]} exposures)' for p in people])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel('Mean angular error (°)', fontsize=12)
    ax.grid(axis='x', color='#dde3e8')
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(.5,1.015), ncol=len(series), frameon=False)
    fig.suptitle('FaceOLAT direction models on BecomingLit', y=.985, fontsize=16, weight='semibold')
    fig.subplots_adjust(left=.25,right=.95,top=.76,bottom=.16)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


@torch.inference_mode()
def evaluate(root, *, output=None):
    output_dir = output or root
    manifest = read_json(root/'qualification.json')
    inputs, rows, excluded = [], [], []
    pairs=list(checkpoints())
    with gpu_lane():
        for person,take in manifest['included'].items():
            cal=root/person/'calibration'
            K,T=camera_geometry(read_json(cal/'camera_calibration.json'),take['camera'])
            ccm=np.asarray(read_json(cal/'color_calibration.json')[take['camera']],dtype=np.float32)
            lamps=np.asarray(read_json(cal/'light_pattern_metadata.json')['light_positions'])
            opencv_lamps=(lamps@T[:3,:3].T+T[:3,3])*1000
            for row in take['exposures']:
                try:
                    path=capture_path(root,take,row['frame'])
                    image=native(path,take['size'])
                    values, origin, count=model_inputs(image,row,K,ccm)
                except (OSError,ValueError,RuntimeError) as exc:
                    excluded.append({'person':person,'frame':row['frame'],'reason':str(exc)})
                    continue
                truth=unit((opencv_lamps[row['lamp']]-origin)*AXES)
                inputs.append(values)
                rows.append({'person':person,'sequence':take['sequence'],'camera':take['camera'],'frame':row['frame'],
                             'lamp':row['lamp'],'truth_vector':truth.tolist(),'truth_az_el_deg':np.rad2deg(angles(truth)).tolist(),
                             'native_samples':count,'quality':row['quality'],'capture_sha256':file_hash(path),'models':{}})
        if not rows or not pairs:
            raise ValueError('Both eligible held-out exposures and completed paired checkpoints are required')
        images=torch.stack(inputs)
        encoder=lighting.backbone()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            encoded=lighting.patch_features(encoder,images.flatten(0,1)).unflatten(0,images.shape[:2])
        del encoder
        for key,regime,modes in pairs:
            for arm,checkpoint in modes.items():
                model=lighting.Estimator(regime=='scratch').cuda().eval()
                model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
                active=lighting.ARMS[arm]
                source=images if regime=='scratch' else encoded
                output=[]
                for i in range(0,len(rows),8):
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        out=model([source[i:i+8,v][:,None] for v in active])[:,0,1:4]
                    output.extend(out.cpu().numpy())
                for row,direction in zip(rows,output,strict=True):
                    if not np.isfinite(direction).all() or np.linalg.norm(direction)<1e-7:
                        raise ValueError(f'Invalid model prediction from {key}/{arm}')
                    row['models'].setdefault(key,{})[arm]={'az_el_deg':np.rad2deg(angles(direction)).tolist(),
                        'error_deg':float(angular(direction,row['truth_vector']))}
                del model
    result=summary(rows,[x[0] for x in pairs])
    primary = 'training-full/frozen'
    write_json(output_dir/'paired-transfer.json',{
        'primary':primary,'calibration':'Released camera and lamps; eye geometry from fully lit tracking images.',
        'qualification_sha256':file_hash(root/'qualification.json'),
        'checkpoints':{p:{m:{'path':str(f),'sha256':file_hash(f)} for m,f in modes.items()} for p,_,modes in pairs},
        'sample_definition':'All input arms use the same tracked, open-eye exposures. One independently recovered 336-pixel chart per eye.',
        'excluded_after_tracking':excluded,'summary':result,'exposures':rows})
    if primary in result:
        plot_comparison(result[primary], output_dir/'paired-transfer.png')
    for key,value in result.items():
        print(key,value['subject_weighted_mean_deg'],value['people_improved'],'/',value['people'],'people improved',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('qualify','evaluate'))
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output', type=Path, help='Write the evaluation without replacing the original transfer report.')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    if args.phase == 'qualify':
        qualify(args.root)
    else:
        evaluate(args.root, output=args.output)


if __name__=='__main__':
    main()
