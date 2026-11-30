"""Run one visual harvest at the verified stop without starting chassis control."""

import argparse
from pathlib import Path
import sys

import rclpy
from rclpy.utilities import remove_ros_args

from .orbot import OrBotHarvester
from .orchard_visual_scene import branch_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--station", choices=("66", "27", "original"), default="66")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    rclpy.init()
    arm = OrBotHarvester(args.scenario, args.output / "harvest.json", remote_cameras=True)
    try:
        arm.wait_observation()
        arm.parking_fixture(True)
        arm.transit_hold(False)
        arm.report.update(status="picking", executed=True)
        arm.harvest_visible(args.output / "pickup_01", None if args.station == "original" else branch_geometry())
        arm.transit_hold(True)
        arm.report["status"] = "succeeded"
        arm.event("finished", status="succeeded")
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception as error:
        arm.report.update(status="failed", error=str(error))
        arm.event("finished", status="failed")
        raise
    finally:
        arm.destroy_node()
        rclpy.try_shutdown()
