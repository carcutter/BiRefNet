"""Canonical multi-domain *view* labels for car-image segmentation.

The segmentation task (foreground car region vs background) is shared across several very
different image distributions — the "views" or "domains":

    interior          cabin shots, the interior "gold" dataset
    interior_details  interior close-ups / refinement crops (dashboard, stitching, trim...)
    exterior          full exterior car shots
    exterior_details  exterior close-ups / rim & wheel crops
    interior_360      360° panoramas (equirectangular, cube faces, or square strips)

A training row's view is taken, in order of preference, from:
  1. an explicit ``view`` column in the CSV   (authoritative — written by the CSV builder);
  2. the legacy ``dataset`` column + image path, mapped by ``canonical_view`` (a heuristic
     fallback for CSVs that predate the ``view`` column).

``canonical_view`` is intentionally conservative — it only exists so old CSVs still get a
reasonable view; new multi-domain CSVs should carry the ``view`` column explicitly so the
mapping is never guessed.
"""

# The canonical view vocabulary. Order is not significant; this is the set training code and
# MODELS.md refer to. Keep in sync with tools/build_multidomain_csv.py and docs/MULTIDOMAIN.md.
VIEWS = ('interior', 'interior_details', 'exterior', 'exterior_details', 'interior_360')
DEFAULT_VIEW = 'interior'

# Specific tokens only — a bare '360'/'pano'/'strip' matches UUID fragments and dealer names in
# full file paths, so we key on the 360 folder/tile naming the pipeline actually produces
# (interior_360 folders, make_360_tiles.py cube/strip tiles, equirect sources).
_PANO_KEYS = ('interior_360', 'cubemap', '__cube_', 'equirect', 'notbg_cube', 'notbg_strip', 'panorama')
_DETAIL_KEYS = ('detail', 'closeup', 'close-up', 'close_up', 'refinement', 'rim', 'wheel')
_EXTERIOR_KEYS = ('exterior', 'exterieur', 'extérieur', 'outside')


def canonical_view(raw='', image_path='', default=DEFAULT_VIEW):
    """Map a legacy ``dataset`` column value (and optionally the image path) to a canonical view.

    Heuristic fallback only — an explicit ``view`` column always takes precedence upstream.
    Two independent axes are decided from keywords, then combined:
      * pano   : 360 content overrides everything to ``interior_360`` (scanned in raw AND path,
                 because 360 tiling shows up in the filename, e.g. ``..__cubemap_front.jpg``);
      * base   : exterior vs interior (default interior);
      * detail : whether it is a close-up / rim / wheel / refinement crop.

    The base/detail axes are read from the ``dataset`` label (``raw``) in preference to the image
    path: the on-disk ``details/`` folder is a grab-bag that also holds full exterior originals, so
    the path's folder names are an unreliable signal. The path is used only when ``raw`` is empty.
    """
    raw = str(raw or '').lower()
    path = str(image_path or '').lower()
    if not (raw or path):
        return default
    if any(k in (raw + ' ' + path) for k in _PANO_KEYS):
        return 'interior_360'
    label = raw if raw else path          # prefer the explicit dataset label over the noisy path
    base = 'exterior' if any(k in label for k in _EXTERIOR_KEYS) else 'interior'
    if any(k in label for k in _DETAIL_KEYS):
        return base + '_details'
    return base


def view_for_row(row, image_path='', view_column='view', derive=True, default=DEFAULT_VIEW):
    """Resolve a CSV row's view: explicit ``view`` column first, else derive from ``dataset``.

    ``row`` is a dict (csv.DictReader). Returns a canonical view string, or ``default`` when
    nothing is available and ``derive`` is off.
    """
    explicit = (row.get(view_column) or '').strip()
    if explicit:
        return explicit
    if derive:
        return canonical_view(raw=(row.get('dataset') or ''), image_path=image_path, default=default)
    return default
