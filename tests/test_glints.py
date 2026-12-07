import numpy as np

from reverse_cinematography.glints import correct_direction, measure_glint, strongest_glint
from reverse_cinematography.sphere import angular, xyz


def test_glint_uses_visible_aperture_and_tracks_subpixels():
    y, x = np.ogrid[:31, :31]
    aperture = (x - 15)**2 + (y - 15)**2 < 10**2
    signal = np.exp(-((x - 17.2)**2 + (y - 14.4)**2) / 1.8)
    signal[2, 2] = 8
    image = np.repeat(signal[..., None], 3, axis=-1).astype(np.float32)
    point, contrast = strongest_glint(image, aperture)
    assert np.linalg.norm(point - [17.2, 14.4]) < .4
    assert contrast > 0
    assert strongest_glint(np.ones_like(image), aperture) is None


def test_glint_pipeline_traces_and_repeats_with_a_resolved_gaze():
    y, x = np.ogrid[:41, :41]
    aperture = (x - 20)**2 + (y - 20)**2 < 16**2
    signal = np.exp(-((x - 23.)**2 + (y - 20.)**2) / 2)
    image = np.repeat(signal[..., None], 3, axis=-1).astype(np.float32)
    phi = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    tilt = .35
    points = 20 + 16 * np.stack((np.cos(tilt) * np.cos(phi), np.sin(phi)), axis=1)
    k = np.array([[500., 0., 20.], [0., 500., 20.], [0., 0., 1.]])
    gaze = np.array([np.sin(tilt), 0., -np.cos(tilt)])
    args = (image, aperture, [0, 0, 41, 41], points, k, gaze, 2)
    report = measure_glint(*args)
    assert report == measure_glint(*args)
    assert report["status"] == "measured"
    assert report["direction"][0] > 0
    assert report["spread_deg"] < 20


def test_correction_requires_stable_and_consistent_eye_rays():
    face, near, far = [xyz(np.radians(angle), 0.) for angle in (0, 20, -50)]
    one = {"status": "measured", "direction": near, "spread_deg": 4}
    two = {"status": "measured", "direction": far, "spread_deg": 3}
    corrected, status = correct_direction(face, [one], 5, False, .5)
    assert status == "accepted"
    assert np.isclose(angular(corrected, face), 10)
    assert correct_direction(face, [one, two], 5, True, .5)[1] == "eyes disagree"
    assert correct_direction(face, [one], 5, True, .5)[1] == "too few stable eye rays"
    recovered, status = correct_direction(face, [two], 5, False, .5)
    assert status == "eyes and face disagree"
    assert np.array_equal(recovered, face)
