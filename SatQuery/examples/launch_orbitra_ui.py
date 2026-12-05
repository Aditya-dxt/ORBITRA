"""CLI launcher for the ORBITRA interactive SatQuery + ARES Mission Control server.

Usage:
    python SatQuery/examples/launch_orbitra_ui.py
    python SatQuery/examples/launch_orbitra_ui.py --port 8050 --no-browser
"""

import argparse
from pathlib import Path
import sys

SATQUERY_ROOT = Path(__file__).resolve().parents[1]
if str(SATQUERY_ROOT) not in sys.path:
    sys.path.insert(0, str(SATQUERY_ROOT))

from satquery.data.dashboard_generator import MissionDashboardGenerator
from satquery.web_server import run_server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch ORBITRA Mission Control interactive web server."
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="HTTP port to listen on (default: 8000)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser tab on startup",
    )
    args = parser.parse_args()

    out_html = (
        SATQUERY_ROOT / "exports" / "visualizations" / "orbitra_mission_dashboard.html"
    )
    MissionDashboardGenerator().generate_html(str(out_html))
    run_server(host=args.host, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
