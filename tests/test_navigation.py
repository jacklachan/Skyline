"""Tests for the NavigationEngine module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.navigation import GPSCoord, NavigationEngine


def make_config():
    return {
        "mission": {
            "waypoint_spacing_m": 100.0,
            "waypoint_reach_radius_m": 3.0,
            "landing_proximity_m": 15.0,
            "cruise_altitude_m": 25.0,
        }
    }


def test_haversine_zero():
    a = GPSCoord(12.9716, 77.5946)
    assert NavigationEngine.haversine_distance(a, a) == 0.0


def test_haversine_known():
    # Bengaluru to ~1km away
    a = GPSCoord(12.9716, 77.5946)
    b = GPSCoord(12.9806, 77.5946)
    d = NavigationEngine.haversine_distance(a, b)
    assert 990 < d < 1010  # ~1000m


def test_bearing_north():
    a = GPSCoord(12.0, 77.0)
    b = GPSCoord(13.0, 77.0)
    bearing = NavigationEngine.compute_bearing(a, b)
    assert abs(bearing - 0.0) < 1.0 or abs(bearing - 360.0) < 1.0


def test_bearing_east():
    a = GPSCoord(12.0, 77.0)
    b = GPSCoord(12.0, 78.0)
    bearing = NavigationEngine.compute_bearing(a, b)
    assert abs(bearing - 90.0) < 1.0


def test_heading_error():
    assert abs(NavigationEngine.heading_error(0, 90) - 90.0) < 0.01
    assert abs(NavigationEngine.heading_error(350, 10) - 20.0) < 0.01
    assert abs(NavigationEngine.heading_error(10, 350) - (-20.0)) < 0.01


def test_path_generation():
    ne = NavigationEngine(make_config())
    a = GPSCoord(12.9716, 77.5946)
    b = GPSCoord(12.9806, 77.5946)
    wps = ne.generate_path(a, b)
    assert len(wps) >= 2
    assert wps[0].lat == a.lat
    assert wps[-1].lat == b.lat
    # All intermediate + final should have cruise altitude
    for wp in wps[1:]:
        assert wp.alt == 25.0


def test_waypoint_advancement():
    ne = NavigationEngine(make_config())
    a = GPSCoord(12.9716, 77.5946)
    b = GPSCoord(12.9806, 77.5946)
    ne.generate_path(a, b)

    assert ne.nav_state.current_wp_index == 0
    ne.advance_waypoint()
    assert ne.nav_state.current_wp_index == 1

    # Advance all
    while ne.advance_waypoint():
        pass
    assert ne.nav_state.completed


def test_reached_waypoint():
    ne = NavigationEngine(make_config())
    wp = GPSCoord(12.9716, 77.5946)
    ne.nav_state.waypoints = [wp]
    ne.nav_state.current_wp_index = 0

    # At the waypoint
    assert ne.reached_waypoint(GPSCoord(12.9716, 77.5946))
    # Far away
    assert not ne.reached_waypoint(GPSCoord(12.98, 77.60))


def test_near_destination():
    ne = NavigationEngine(make_config())
    ne.nav_state.waypoints = [
        GPSCoord(12.9716, 77.5946),
        GPSCoord(12.9720, 77.5950),
    ]
    # Very close to destination
    assert ne.near_destination(GPSCoord(12.9720, 77.5950))
    # Far from destination
    assert not ne.near_destination(GPSCoord(12.9716, 77.5946))


if __name__ == "__main__":
    test_haversine_zero()
    test_haversine_known()
    test_bearing_north()
    test_bearing_east()
    test_heading_error()
    test_path_generation()
    test_waypoint_advancement()
    test_reached_waypoint()
    test_near_destination()
    print("All navigation tests passed [OK]")
