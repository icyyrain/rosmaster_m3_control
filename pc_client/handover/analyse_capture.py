#!/usr/bin/env python3

"""Turn hand-capture sessions into the two numbers the demo needs.

1. **Colour margins.** For every candy and skin mark, the Lab chroma under it
   and its projection on each colour direction the detector knows. A colour
   works for the demo when candy sits well above the threshold and skin well
   below it, on the same direction. The chroma is re-measured from the saved
   JPEG rather than trusted from the mark, so a change here re-scores old data.

2. **Hover drift.** For each clip, where the hovering hand is in 3D at every
   frame, then how far it wanders: overall spread, speed, and the largest move
   inside windows of 0.5, 1 and 2 seconds. The last one sets how long the arm
   may take between "seen the palm" and "sweet released" before the palm has
   moved by more than the drop can tolerate.

The hand locator here is deliberately simple and provisional: the biggest
region standing 30-300 mm above the fitted table, and the 100 mm of it nearest
the robot (the hand end of an arm reaching in). It moves with the hand, which
is all a drift measurement needs; it is not a palm centre. A keypoint model
can replace `locate_hand` later without touching the statistics.

Nothing here talks to the robot. Run from the repository root:

    python -m pc_client.handover.analyse_capture
    python -m pc_client.handover.analyse_capture --root datasets/hand_capture --json report.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy

import reach_candy
import table_plane
from pc_client.handover import capture

DIRECTIONS = tuple(reach_candy.COLOUR_DIRECTIONS)
THRESHOLD = float(reach_candy.DEFAULT_CHROMA)
GOOD_MARGIN = 6.0                 # projection units clear of the threshold, each side

HAND_MIN_HEIGHT_MM = 30.0
HAND_MAX_HEIGHT_MM = 300.0
HAND_MIN_PIXELS = 400             # at 640 x 360 depth
HAND_END_MM = 100.0
DRIFT_WINDOWS_S = (0.5, 1.0, 2.0)


# ---- loading -----------------------------------------------------------------

def load_sessions(root):
    """[(session_dir, session_meta, [frame records])] for every session under root."""
    sessions = []
    for meta_path in sorted(Path(root).glob('*/session.json')):
        folder = meta_path.parent
        frames_path = folder / 'frames.jsonl'
        try:
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        frames = []
        if frames_path.exists():
            for line in frames_path.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line:
                    try:
                        frames.append(json.loads(line))
                    except ValueError:
                        pass
        sessions.append((folder, meta, frames))
    return sessions


# ---- colour margins ------------------------------------------------------------

def project(a, b, directions=DIRECTIONS):
    """{direction: projection of (a*, b*) on it}, as chroma_mask computes it."""
    result = {}
    for name in directions:
        dx, dy = reach_candy.COLOUR_DIRECTIONS[name]
        result[name] = (a * dx + b * dy) / math.hypot(dx, dy)
    return result


def colour_samples(sessions):
    """One dict per candy or skin mark, with its chroma re-measured from the image."""
    samples = []
    for folder, meta, frames in sessions:
        for frame in frames:
            marks = frame.get('marks') or []
            if not marks:
                continue
            path = folder / frame['colour'] if frame.get('colour') else None
            image = cv2.imread(str(path)) if path is not None and path.exists() else None
            for mark in marks:
                chroma = capture.chroma_at(image, mark['x'], mark['y']) if image is not None else None
                if chroma is None:
                    if 'a' not in mark or 'b' not in mark:
                        continue
                    chroma = (mark.get('L'), float(mark['a']), float(mark['b']))
                lightness, a, b = chroma
                samples.append({
                    'label': mark['label'],
                    'candy': meta.get('candy') if mark['label'] == 'candy' else None,
                    'subject': meta.get('subject'),
                    'lighting': meta.get('lighting'),
                    'session': folder.name,
                    'frame': frame.get('index'),
                    'L': lightness, 'a': a, 'b': b,
                    'projection': project(a, b),
                })
    return samples


def _percentile(values, q):
    return float(numpy.percentile(numpy.asarray(values, float), q)) if values else None


def colour_report(samples, threshold=THRESHOLD, good_margin=GOOD_MARGIN):
    """Per direction: how skin and each candy type sit against the threshold.

    `candy_margin` is how far the dimmest 5 % of a candy's marks stay above the
    threshold; `skin_margin` how far the brightest 5 % of skin stays below it.
    A direction suits a candy when both are at least `good_margin`.
    """
    skin = [s for s in samples if s['label'] == 'skin']
    candy_types = sorted({s['candy'] or 'unlabelled' for s in samples if s['label'] == 'candy'})
    report = {'threshold': threshold, 'good_margin': good_margin,
              'skin_marks': len(skin), 'candies': {}, 'directions': {}}
    for name in DIRECTIONS:
        skin_values = [s['projection'][name] for s in skin]
        entry = {
            'skin_p95': _percentile(skin_values, 95),
            'skin_max': max(skin_values) if skin_values else None,
            'skin_margin': (threshold - _percentile(skin_values, 95)) if skin_values else None,
            'candies': {},
        }
        for candy in candy_types:
            values = [s['projection'][name] for s in samples
                      if s['label'] == 'candy' and (s['candy'] or 'unlabelled') == candy]
            p5 = _percentile(values, 5)
            candy_margin = p5 - threshold if values else None
            suits = (candy_margin is not None and entry['skin_margin'] is not None
                     and candy_margin >= good_margin and entry['skin_margin'] >= good_margin)
            entry['candies'][candy] = {'marks': len(values), 'p5': p5,
                                       'min': min(values) if values else None,
                                       'candy_margin': candy_margin, 'suits': suits}
        report['directions'][name] = entry
    for candy in candy_types:
        best = None
        for name in DIRECTIONS:
            item = report['directions'][name]['candies'][candy]
            skin_margin = report['directions'][name]['skin_margin']
            if item['candy_margin'] is None or skin_margin is None:
                continue
            worst = min(item['candy_margin'], skin_margin)
            if best is None or worst > best[1]:
                best = (name, worst)
        report['candies'][candy] = {
            'best_direction': best[0] if best else None,
            'worst_side_margin': best[1] if best else None,
            'suits': bool(best and best[1] >= good_margin),
        }
    return report


def format_colour_report(report):
    lines = []
    candies = sorted(report['candies'])
    lines.append('Colour margins (threshold {:.0f}, wanted {:.0f} clear each side; '
                 '{} skin marks)'.format(report['threshold'], report['good_margin'],
                                         report['skin_marks']))
    if not candies and not report['skin_marks']:
        lines.append('  no candy or skin marks found')
        return '\n'.join(lines)
    header = '  {:<9} {:>9}'.format('direction', 'skin p95')
    for candy in candies:
        header += ' {:>16}'.format(candy[:16])
    lines.append(header)
    for name in DIRECTIONS:
        entry = report['directions'][name]
        row = '  {:<9} {:>9}'.format(name, '-' if entry['skin_p95'] is None
                                     else '{:+.1f}'.format(entry['skin_p95']))
        for candy in candies:
            item = entry['candies'][candy]
            cell = '-' if item['p5'] is None else '{:+.1f}{}'.format(item['p5'], ' ok' if item['suits'] else '')
            row += ' {:>16}'.format(cell)
        lines.append(row)
    lines.append('  (candy columns: 5th percentile of the candy marks; "ok" = both sides clear)')
    for candy in candies:
        summary = report['candies'][candy]
        if summary['best_direction'] is None:
            lines.append('  {}: no skin marks to compare against'.format(candy))
        else:
            lines.append('  {}: best direction {} with the tighter side {:+.1f} clear -> {}'.format(
                candy, summary['best_direction'], summary['worst_side_margin'],
                'usable' if summary['suits'] else 'NOT safely separable from skin'))
    return '\n'.join(lines)


# ---- hover drift ---------------------------------------------------------------

def locate_hand(depth, plane):
    """3D point (mm, depth camera frame) at the hand end of the reaching arm, or None."""
    normal, offset, _ = plane
    points = table_plane.to_points(depth)
    valid = (depth > table_plane.NEAR_MM) & (depth < table_plane.FAR_MM)
    height = points @ normal + offset
    mask = (valid & (height > HAND_MIN_HEIGHT_MM) & (height < HAND_MAX_HEIGHT_MM)).astype(numpy.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, numpy.ones((3, 3), numpy.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return None
    best = 1 + int(numpy.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[best, cv2.CC_STAT_AREA] < HAND_MIN_PIXELS:
        return None
    blob = points[labels == best]
    # "Towards the robot": image-down, laid flat on the table plane.
    down = numpy.array([0.0, 1.0, 0.0])
    toward = down - (down @ normal) * normal
    toward /= numpy.linalg.norm(toward)
    along = blob @ toward
    end = blob[along > along.max() - HAND_END_MM]
    return end.mean(axis=0)


def drift_stats(times, points, windows=DRIFT_WINDOWS_S):
    """Spread, speed and windowed movement of a track of 3D points (mm, seconds)."""
    times = numpy.asarray(times, float)
    points = numpy.asarray(points, float)
    result = {'frames': int(len(times))}
    if len(times) < 2:
        return result
    order = numpy.argsort(times)
    times, points = times[order], points[order]
    result['duration_s'] = float(times[-1] - times[0])
    centre = numpy.median(points, axis=0)
    radial = numpy.linalg.norm(points - centre, axis=1)
    result['spread_p95_mm'] = float(numpy.percentile(radial, 95))
    result['spread_max_mm'] = float(radial.max())
    result['axis_std_mm'] = [float(v) for v in points.std(axis=0)]
    dt = numpy.diff(times)
    keep = dt > 1e-6
    speed = numpy.linalg.norm(numpy.diff(points, axis=0), axis=1)[keep] / dt[keep]
    if speed.size:
        result['speed_p50_mm_s'] = float(numpy.percentile(speed, 50))
        result['speed_p95_mm_s'] = float(numpy.percentile(speed, 95))
    result['window_move_mm'] = {}
    for window in windows:
        moves = []
        for i in range(len(times)):
            j = int(numpy.searchsorted(times, times[i] + window, side='right'))
            if times[j - 1] - times[i] < 0.8 * window:
                break                      # not enough clip left for a full window
            moves.append(float(numpy.linalg.norm(points[i:j] - points[i], axis=1).max()))
        if moves:
            result['window_move_mm'][str(window)] = {
                'p50': float(numpy.percentile(moves, 50)),
                'p95': float(numpy.percentile(moves, 95)),
                'max': float(max(moves)), 'windows': len(moves)}
    return result


def clip_tracks(sessions, rng):
    """{(session, clip): track dict} with the hand position at every clip frame."""
    tracks = {}
    for folder, meta, frames in sessions:
        by_clip = {}
        for frame in frames:
            if frame.get('kind') == 'clip' and frame.get('depth'):
                by_clip.setdefault(frame.get('clip'), []).append(frame)
        for clip, clip_frames in sorted(by_clip.items(), key=lambda item: str(item[0])):
            plane = None
            times, points, missing = [], [], 0
            done = set()
            for frame in clip_frames:
                # Colour runs faster than depth, so several frames share one depth file.
                if frame['depth'] in done:
                    continue
                done.add(frame['depth'])
                depth = cv2.imread(str(folder / frame['depth']), cv2.IMREAD_UNCHANGED)
                if depth is None:
                    missing += 1
                    continue
                if plane is None:
                    plane = table_plane.fit_plane(depth, rng)
                    if plane is None:
                        missing += 1
                        continue
                point = locate_hand(depth, plane)
                if point is None:
                    missing += 1
                    continue
                times.append(float(frame.get('depth_stamp') or frame.get('colour_stamp')))
                points.append(point)
            tracks[(folder.name, clip)] = {
                'scene': meta.get('scene'), 'subject': meta.get('subject'),
                'lighting': meta.get('lighting'), 'missing': missing,
                'times': times, 'points': points}
    return tracks


def drift_report(tracks):
    """Per clip stats, plus the windowed movement pooled over every clip."""
    clips = {}
    pooled = {str(w): [] for w in DRIFT_WINDOWS_S}
    for (session, clip), track in tracks.items():
        stats = drift_stats(track['times'], track['points'])
        stats.update(scene=track['scene'], subject=track['subject'],
                     lighting=track['lighting'], missing=track['missing'])
        clips['{}#{}'.format(session, clip)] = stats
        for window, values in stats.get('window_move_mm', {}).items():
            pooled[window].append(values['p95'])
    summary = {window: {'clips': len(values), 'worst_clip_p95_mm': max(values) if values else None,
                        'median_clip_p95_mm': float(numpy.median(values)) if values else None}
               for window, values in pooled.items()}
    return {'clips': clips, 'summary': summary,
            'locator': 'provisional: hand end of the biggest region 30-300 mm above the table'}


def format_drift_report(report):
    lines = ['Hover drift ({})'.format(report['locator'])]
    if not report['clips']:
        lines.append('  no clips with depth found')
        return '\n'.join(lines)
    lines.append('  {:<44} {:>6} {:>8} {:>9} {:>9} {:>9}'.format(
        'clip', 'frames', 'p95 mm', '0.5 s', '1 s', '2 s'))
    for name, stats in sorted(report['clips'].items()):
        moves = stats.get('window_move_mm', {})

        def cell(window):
            value = moves.get(window)
            return '-' if value is None else '{:.0f}'.format(value['p95'])
        lines.append('  {:<44} {:>6} {:>8} {:>9} {:>9} {:>9}'.format(
            name[:44], stats['frames'],
            '-' if 'spread_p95_mm' not in stats else '{:.0f}'.format(stats['spread_p95_mm']),
            cell('0.5'), cell('1.0'), cell('2.0')))
    lines.append('  (window columns: 95th percentile of the largest move inside any window of that length)')
    for window, item in sorted(report['summary'].items(), key=lambda kv: float(kv[0])):
        if item['clips']:
            lines.append('  {} s window: worst clip {:.0f} mm, median clip {:.0f} mm'.format(
                window, item['worst_clip_p95_mm'], item['median_clip_p95_mm']))
    return '\n'.join(lines)


# ---- command line ----------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', default=str(capture.OUTPUT_ROOT),
                        help='Folder holding the capture sessions.')
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    parser.add_argument('--good-margin', type=float, default=GOOD_MARGIN)
    parser.add_argument('--skip-colour', action='store_true')
    parser.add_argument('--skip-drift', action='store_true')
    parser.add_argument('--json', help='Also write the full results here.')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sessions = load_sessions(args.root)
    print('{} sessions under {}'.format(len(sessions), args.root))
    results = {'root': str(args.root), 'sessions': len(sessions)}
    if not args.skip_colour:
        samples = colour_samples(sessions)
        results['colour'] = colour_report(samples, args.threshold, args.good_margin)
        results['colour_samples'] = samples
        print(format_colour_report(results['colour']))
    if not args.skip_drift:
        tracks = clip_tracks(sessions, numpy.random.default_rng(0))
        results['drift'] = drift_report(tracks)
        print(format_drift_report(results['drift']))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, default=float), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
