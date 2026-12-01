"""Generate paired ASG-v2 novel-view panels and the matching metric JSON."""

import os
import sys

from evaluate_asg_v2 import main


if __name__ == "__main__":
    if "--visualization-dir" not in sys.argv:
        checkpoint = sys.argv[sys.argv.index("--checkpoint") + 1]
        sys.argv.extend(("--visualization-dir",
                         os.path.join(os.path.dirname(checkpoint),
                                      "visualizations-novel-view")))
    if "--visualization-count" not in sys.argv:
        sys.argv.extend(("--visualization-count", "10"))
    main()
