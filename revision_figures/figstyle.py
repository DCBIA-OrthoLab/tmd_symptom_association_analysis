"""Shared Nature Communications style for every make_figureN.py (taken from make_figure3.py)."""
import os, sys
import matplotlib
from PIL import Image
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get('TMD_ROOT', 'data')  # folder holding the private inputs (see README)
AUDIT = os.path.join(ROOT, 'tmd_audit')
# tmd_audit was reorganised on 2026-09-25: results files now sit in tmd_audit/ itself and the
# patient spreadsheet + pronoun screen in tmd_audit/holdout/ (same files, checksum-verified)
RES = AUDIT
REV = os.path.join(HERE, '..', 'revision_stats', 'output')
DATA = os.path.join(AUDIT, 'holdout')
sys.path.insert(0, AUDIT)

MM = 1 / 25.4
MAX_W, MAX_H = 180 * MM, 225 * MM      # Nat Commun full width; stay under a page
ORANGE, BLUE, DARK, GREY = '#E69F00', '#2C87C3', '#0F4C63', '#BDBDBD'
PURPLE, RED, GREEN, TEAL, SLATE = '#8E44AD', '#E74C3C', '#27AE60', '#1ABC9C', '#7F8C8D'
NOTE = '#555555'
AGE_COLS = {'12-19': ORANGE, '20-39': PURPLE, '40-59': DARK}
DOMAIN_COLS = {'musculoskeletal': BLUE, 'pain': RED, 'functional': GREEN,
               'otologic': ORANGE, 'sleep_airway': TEAL, 'systemic': PURPLE,
               'treatment': SLATE, 'patient_data': '#95A5A6', 'cross': '#AAAAAA'}

plt.rcParams.update({
    'font.family': 'Liberation Sans',       # metric clone of Arial
    'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 4,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})
MIN_PT = 5.0   # Nat Commun floor; nothing on the page may be smaller


def letter(fig, axis, ch, x=None):
    """Bold 8 pt panel letter at the left edge of the panel's column, level with its title."""
    pos = axis.get_position()
    if x is None:
        x = 0.008 if pos.x0 < 0.5 else 0.515
    fig.text(x, pos.y1 + 0.012, ch, fontsize=8, fontweight='bold', va='bottom', ha='left')


def pretty(name):
    """feature id -> sentence-case label."""
    s = name.replace('_present', '').replace('_', ' ')
    s = s.replace('tmj', 'TMJ')
    return s[0].upper() + s[1:]


def save(fig, stem):
    out = os.path.join(HERE, stem)
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.tif', dpi=300, pil_kwargs={'compression': 'tiff_lzw'})   # submission: 300 dpi TIFF
    _im = Image.open(out + '.tif'); _im.load()                     # journals reject alpha channels:
    Image.alpha_composite(Image.new('RGBA', _im.size, 'white'), _im.convert('RGBA')).convert('RGB')\
        .save(out + '.tif', dpi=(300, 300), compression='tiff_lzw')  # flatten to RGB on white
    fig.savefig(out + '.png', dpi=300)
    fig.savefig(out + '_preview.png', dpi=150)
    w, h = fig.get_size_inches()
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
    print(f'wrote {out}.{{pdf,tif,png}}  size {w/MM:.0f} x {h/MM:.0f} mm  '
          f'fonts {min(sizes)}-{max(sizes)} pt')
    assert w <= MAX_W + 1e-6 and h <= MAX_H + 1e-6, 'figure larger than the page'
    assert min(sizes) >= MIN_PT, f'text below {MIN_PT} pt'
