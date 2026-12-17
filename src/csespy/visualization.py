"""Plotting utilities."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

# Bar style per hue value, in sorted hue order: first solid, the rest lighter + hatched.
HATCHES = [None, "////", "\\\\\\\\", "xx", "..", "++"]


def _merge_close(df, start, end, tol):
    """Merge intervals closer than tol into (start, duration) bars."""
    bars = []
    for s, e in df.sort_values(start)[[start, end]].itertuples(index=False):
        if bars and s - bars[-1][1] < tol:
            bars[-1][1] = max(bars[-1][1], e)
        else:
            bars.append([s, e])
    return [(s, e - s) for s, e in bars]


def plot_gantt(df, start="start_ts", end="end_ts", channel="channel", hue="direction",
               title=None, ax=None, min_gap=None):
    """Gantt-like timeline: one bar per interval, one row per channel, time on x.

    Required df structure, one row per interval (e.g. one file):

    | column    | dtype          | meaning                                           |
    |-----------|----------------|---------------------------------------------------|
    | `start`   | datetime64     | interval start                                    |
    | `end`     | datetime64     | interval end (>= start)                           |
    | `channel` | any hashable   | y-axis row; also sets the bar colour              |
    | `hue`     | any hashable   | optional, bar style within a row (e.g. direction) |

    Other columns are ignored. Slice df beforehand to choose the time range: the
    x-axis spans exactly the data. Rows and hue values are drawn in sorted order;
    the first hue value is solid, the others lighter with a different hatch each.

    With `min_gap`, consecutive intervals of a channel separated by less than
    `min_gap` are merged into one plain bar (hue is not drawn), so only holes
    >= `min_gap` stay visible. Useful over long periods, where thousands of thin
    bars render as fake stripes (e.g. `min_gap="1h"` for a month of files).

    Args:
        df (pd.DataFrame): Intervals, as described above.
        start (str, optional): Start time column. Defaults to "start_ts".
        end (str, optional): End time column. Defaults to "end_ts".
        channel (str, optional): Row/colour column. Defaults to "channel".
        hue (str | None, optional): Style column; None for plain bars.
            Defaults to "direction".
        title (str, optional): Plot title. Defaults to None.
        ax (matplotlib.axes.Axes, optional): Axes to draw on; a new figure is
            created if None.
        min_gap (str | pd.Timedelta, optional): Smallest hole to display; shorter
            holes are merged. Anything `pd.Timedelta` accepts ("1h", "30min").
            Defaults to None (every interval drawn, with hue).

    Returns:
        matplotlib.axes.Axes: The axes.
    """
    channels = sorted(df[channel].unique())
    colors = dict(zip(channels, sns.color_palette("colorblind", len(channels))))
    hue_values = sorted(df[hue].dropna().unique()) if hue else []
    styles = {v: dict(alpha=1 if i == 0 else 0.45, hatch=HATCHES[i % len(HATCHES)])
              for i, v in enumerate(hue_values)}

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 1.5 + 0.6 * len(channels)))
    t0, t1 = df[start].min(), df[end].max()
    show_hue = bool(hue_values) and min_gap is None

    for row, ch in enumerate(channels):
        sub = df[df[channel] == ch]
        y = (row - 0.35, 0.7)
        if min_gap is not None:
            ax.broken_barh(_merge_close(sub, start, end, tol=pd.Timedelta(min_gap)), y,
                           facecolor=colors[ch], linewidth=0)
            continue
        if not show_hue:
            ax.broken_barh(list(zip(sub[start], sub[end] - sub[start])), y,
                           facecolor=colors[ch], linewidth=0)
            continue
        for value, d in sub.groupby(hue):
            bars = list(zip(d[start], d[end] - d[start]))
            ax.broken_barh(bars, y, facecolor=colors[ch], edgecolor="white",
                           linewidth=0, **styles[value])

    ax.set_yticks(range(len(channels)), channels)
    ax.set_xlim(t0, t1)
    ax.grid(axis="x", alpha=0.3)
    if title:
        ax.set_title(title, loc="left")
    if show_hue:
        handles = [Patch(facecolor="0.4", edgecolor="white", label=str(v), **styles[v])
                   for v in hue_values]
        ax.legend(handles=handles, title=hue, loc="upper left",
                  bbox_to_anchor=(1.005, 1), frameon=False)
    ax.figure.tight_layout()
    return ax
