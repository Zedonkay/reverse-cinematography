import numpy as np
from scipy.spatial.transform import Rotation

from reverse_cinematography.optics import reflect
from reverse_cinematography.sphere import angular, unit


def test_ellipsoid_backtrace_matches_parametric_surface_and_reflection():
    # Construct known surface points with the parametric form in Nishino–Nayar
    # Eq. 2. Derive outward normals from the two surface tangents.
    radius, p, limbus = 7.8, 0.75, 5.5
    rim = (radius - np.sqrt(radius**2 - p * limbus**2)) / p
    depths = np.linspace(.02, rim - 1e-4, 18)
    azimuths = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    t, phi = [grid.ravel() for grid in np.meshgrid(depths, azimuths)]
    r = np.sqrt(2 * radius * t - p * t**2)
    dr = (radius - p * t) / r
    points = np.c_[r * np.cos(phi), r * np.sin(phi), t]
    dt = np.c_[dr * np.cos(phi), dr * np.sin(phi), np.ones_like(t)]
    dphi = np.c_[-r * np.sin(phi), r * np.cos(phi), np.zeros_like(t)]
    normals = unit(np.cross(dphi, dt))
    outside_hemisphere = 0
    for yaw, pitch in ((0, 0), (13, -7), (-16, 11)):
        pose = Rotation.from_euler('yx', [yaw, pitch], degrees=True)
        apex = np.array([21., -14., 840.])
        inward = pose.apply([0., 0., 1.])
        camera = unit(pose.apply(points) + apex)
        surface_normals = pose.apply(normals)
        reflected = camera - 2 * surface_normals * (camera * surface_normals).sum(axis=1, keepdims=True)
        expected = reflected * [1, -1, -1]
        inside = expected[:, 2] >= 0
        outside_hemisphere += np.count_nonzero(~inside)
        predicted, valid = reflect(camera, apex + rim * inward, -inward)
        np.testing.assert_array_equal(valid, inside)
        assert np.max(angular(predicted[inside], expected[inside])) < 1e-5
    assert outside_hemisphere > 0
