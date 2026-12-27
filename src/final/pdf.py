"""PDF builder wrapper for the integration documents: flattens nested bullets (the project renderer supports one
bullet level) and replaces glyphs missing from the embedded DejaVu font. Uses src/make_report_pdf.build unchanged."""
import re
import sys

from src.make_report_pdf import build
from src.models import common as cm

REP = {"ŷ": "y_hat", "Ŝ": "S_hat", "ĝ": "g_hat", "ê": "e_hat", "ℓ": "l", "ξ̃": "xi~", "ξ": "xi", "⊙": "*"}


def make(src, out, values=None):
    s = open(cm.ROOT / src).read()
    for a, b in REP.items():
        s = s.replace(a, b)
    s = re.sub(r"^ {2,}- ", "- ", s, flags=re.M)
    tmp = cm.ROOT / "integration_final/docs/_pdfsrc" / (src.split("/")[-1])
    tmp.parent.mkdir(exist_ok=True)
    open(tmp, "w").write(s)
    return build(values or {}, src=str(tmp.relative_to(cm.ROOT)), out=out)


if __name__ == "__main__":
    print(make(sys.argv[1], sys.argv[2]))
