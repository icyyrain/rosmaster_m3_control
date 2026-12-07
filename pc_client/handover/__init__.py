"""Hand-over demo: pick the sweet, find a raised palm, drop the sweet into it.

Built on the stable pick pipeline and the red_rl step expert. Like red_rl, the
PC scripts here use sibling absolute imports (``import reach_candy``), so
expose their directory when running ``python -m pc_client.handover...`` from
the repository root.
"""

import sys
from pathlib import Path

_scripts = str(Path(__file__).resolve().parent.parent)
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)
