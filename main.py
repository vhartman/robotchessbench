"""Top-level entry point for ChessBench matches, tournaments, and the live Web UI.

Quick examples:
  # Launch the live Lichess-style 2D chessboard + bullet clock + MuJoCo camera Web UI:
  python3 main.py --web

  # Time-optimal 1v1 bullet match (Compact Agilus 6-DOF vs Yaskawa SG650 SCARA):
  python3 main.py --white optimal --black optimal --robot-white agilus --robot-black scara --off-turn-mode safe_zone

  # Record a GIF/MP4 replay with box pieces:
  python3 main.py --white optimal --black turbo --pieces box --max-plies 8 --video demo.gif

  # Plug in a custom VLA / external policy class:
  python3 main.py --white examples/custom_vla_example.py:DemoChunkedVLAAgent --black magic --obs-white both

  # Run an ELO tournament across planning algorithms:
  python3 main.py --mode tournament --agents optimal turbo fast simple --time-control 15+0
"""

from chessbench.cli import main

if __name__ == "__main__":
    main()
