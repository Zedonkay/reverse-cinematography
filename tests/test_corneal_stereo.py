import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from reverse_cinematography import corneal_stereo as stereo
from reverse_cinematography.sphere import unit


def test_triangulation_from_camera_pixels_at_known_scene_points():
    camera = np.array([[3200., 0, 640], [0, 3200., 480], [0, 0, 1]])
    centers = np.array([[-31., 0, 585], [31., 0, 585]])
    direction = np.array([0., 0, -1.])
    targets = np.array([[-21., 3, 310], [8, -9, 390], [45, -12, 321]])
    eyes = []
    for center in centers:
        xy = center @ camera.T
        start = xy[:2] / xy[2]
        pixels = []
        for point in targets:
            def residual(pixel):
                view = stereo.trace([pixel], camera, center, direction)
                return view.directions[0] - unit(point - view.points[0])
            fit = least_squares(residual, start, gtol=1e-12)
            assert np.linalg.norm(fit.fun) < 1e-9
            pixels.append(fit.x)
        eyes.append(stereo.trace(pixels, camera, center, direction))
    left, right = eyes
    recovered, gap, ranges = stereo.triangulate(left.points, left.directions, right.points, right.directions)
    np.testing.assert_allclose(recovered, targets, atol=1e-6)
    assert (gap < 1e-6).all()
    assert (ranges > 0).all()


def test_paper_curve_and_raster_use_the_same_epipolar_plane():
    camera = np.array([[2500., 0, 640], [0, 2500., 480], [0, 0, 1]])
    left_center = np.array([-31., 2, 570])
    right_center = np.array([31., 7, 600])
    left_axis, right_axis = unit([[.10, -.25, -1.], [-.24, .20, -1.]])
    left = stereo.trace([[503, 482]], camera, left_center, left_axis)
    curve = stereo.paper_curve(left.points[0], left.center, right_center, right_axis, camera)
    samples = curve[np.isfinite(curve).all(axis=-1)]
    assert len(samples) > 60
    right = stereo.trace(samples, camera, right_center, right_axis)
    frame = stereo.stereo_frame(left, right)
    target = stereo.epipolar_coordinates(left, frame)[0, 1]
    np.testing.assert_allclose(stereo.epipolar_coordinates(right, frame)[:, 1], target, atol=1e-7)
    off_curve = samples.mean(axis=0) + [0, 10]
    assert cKDTree(samples).query(off_curve)[0] > 3


def test_raster_preserves_constant_color_and_excludes_missing_pixels():
    matrix, support = stereo.raster_weights([[0, 0], [.1, -.3], [1.1, 0]], (8, 8), (1, 1))
    rgb = (matrix @ np.array([[.4, .2, .9], [.4, .2, .9], [1, 0, 0]])).reshape(8, 8, 3)
    np.testing.assert_allclose(rgb[support], np.broadcast_to([.4, .2, .9], rgb[support].shape))
    np.testing.assert_array_equal(rgb[~support], np.zeros_like(rgb[~support]))


def test_epipolar_patch_matching_stays_in_the_anchor_row():
    rng = np.random.default_rng(12)
    image = rng.random((3, 16, 24), dtype=np.float32)
    validity = np.ones_like(image, dtype=bool)
    target = np.roll(image, 3, axis=-1)
    shift, confidence, matched = stereo.correspond(image, target, validity, validity, 5)
    np.testing.assert_array_equal(shift[:, 3:-3, 4:-7], 3)
    assert confidence[:, 3:-3, 4:-7].min() > .07
    assert matched[:, 3:-3, 4:-7].all()
