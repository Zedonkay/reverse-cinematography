import numpy as np
from PIL import Image
import pytest

from reverse_cinematography.becominglit import RASTER, index_take, light_residual
from reverse_cinematography.io import write_json
from reverse_cinematography.sphere import AXES, angular, unit


def test_near_field_uses_the_surface_point():
    radius, p, limbus = 7.8, .75, 5.5
    apex = np.array([42., -18., 620.])
    x, y = 1.4, -.7
    depth = (radius - np.sqrt(radius**2 - p * (x*x + y*y))) / p
    hit = apex + [x, y, depth]
    normal = unit(np.array([x, y, p*depth-radius]))
    ray = unit(hit)
    reflected = ray - 2 * (ray @ normal) * normal
    lamp = hit + 160 * reflected
    k = np.array([[2100., 0, 1604], [0, 2105, 1100], [0, 0, 1.]])
    pixel = (k @ (hit / hit[2]))[:2]
    rim = (radius - np.sqrt(radius**2 - p * limbus**2)) / p
    _, valid, error = light_residual(pixel, np.linalg.inv(k), apex + [0, 0, rim], [0, 0, -1.], lamp)
    assert valid and error < 1e-5
    assert angular(lamp * AXES, reflected * AXES) > 5


@pytest.mark.parametrize('declared_size', [None, (2200, 3208)])
def test_release_sequence_pairs_tracking_frames_and_holds_out_lamps(tmp_path, declared_size):
    Image.init()
    if Image.registered_extensions().get('.avif') is None:
        pytest.skip('Native AVIF decoder unavailable')
    subject = tmp_path / '1001'
    calibration = subject / 'calibration'
    transform = [[0, -1, 0, .01], [1, 0, 0, -.02], [0, 0, 1, .1]]
    size = declared_size or RASTER
    camera_data = {'fx': 2400, 'fy': 2410, 'cx': size[0]/2, 'cy': size[1]/2}
    if declared_size:
        camera_data.update(width=size[0], height=size[1])
    write_json(calibration / 'camera_calibration.json', {'cam_data': camera_data,
                                                         'world_to_cam': {'222200037': transform}})
    write_json(calibration / 'color_calibration.json', {'222200037': np.eye(3).tolist()})
    lamps = [[.4, .2, -.8], [-.3, .2, -.7], [.0, .6, -.5]]
    pulse = 'light_index_durations'
    patterns = [{pulse: [[0, 200], [1, 200]]}, *[{pulse: [[index, 250]]} for index in range(len(lamps))]]
    write_json(calibration / 'light_pattern_metadata.json', {'light_positions': lamps, 'light_pattern': patterns})
    sequence = subject / 'sequences' / 'EMOTIONS'
    frame_pattern = [0, 1, 2, 0, 3, 1, 0, 2, 3, 0, 2]
    write_json(sequence / 'light_pattern_per_frame.json', list(enumerate(frame_pattern)))
    images = sequence / 'images' / 'cam_222200037'
    images.mkdir(parents=True)
    source = images / 'frame_000000.avif'
    Image.new('RGB', size).save(source)
    for frame in range(1, len(frame_pattern)):
        (images / f'frame_{frame:06d}.avif').hardlink_to(source)
    result = index_take(subject, 'EMOTIONS', '222200037', tmp_path / 'plan.json', calibration_count=1)
    assert result['size'] == list(size)
    assert result['excluded_before_optics']['missing_tracking_pair'] == 1
    assert [row['frame'] for row in result['rows']] == [1, 2, 4, 5, 7, 8]
    assert result['rows'][0]['tracking_ids'] == [0, 3]
    assert result['rows'][0]['lamp_opencv_mm'] == pytest.approx([-190, 380, -700])
    assert {row['lamp'] for row in result['rows'] if row['split'] == 'test'}.isdisjoint(result['calibration_lamps'])
