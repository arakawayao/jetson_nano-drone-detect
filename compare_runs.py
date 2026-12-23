"""Compare complete NX detector logs, not intermediate progress lines."""

import argparse
from pathlib import Path
from statistics import median


def parse(path):
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    starts = [line for line in lines if line.startswith('GPU ready ')]
    ends = [line for line in lines if line.startswith('RESULT ')]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(f'{path}: expected one complete run per file')
    data = dict(part.split('=', 1) for part in (starts[0] + ' ' + ends[0]).replace(',', ' ').split() if '=' in part)
    settings = tuple(data[k] for k in ('source', 'input', 'batch', 'tracking', 'save', 'video_fps'))
    settings += (data.get('single','unknown'),data['frames'])
    counts = tuple(int(data[k]) for k in ('frames_with_boxes', 'boxes', 'ids'))
    fps = float(data['fps'])
    if not (fps > 0 and abs(int(data['frames']) / fps - float(data['seconds'])) < 0.01):
        raise ValueError(f'{path}: inconsistent elapsed time, frame count or FPS')
    return settings, counts, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--before', type=Path, nargs='+', required=True)
    ap.add_argument('--after', type=Path, nargs='+', default=[])
    args = ap.parse_args()
    settings, counts, _ = parse(args.before[0])
    print('source,input,batch,tracking,save,video_fps,single,frames:', *settings)
    print('frames_with_boxes,boxes,ids:', *counts)
    rates = {}
    for group, files in vars(args).items():
        if not files:
            continue
        values = []
        for path in files:
            config, totals, fps = parse(path)
            if config != settings:
                ap.error(f'{path}: changed workload {config}')
            if totals != counts:
                ap.error(f'{path}: changed detection/tracking counts {totals}; verify per-frame results')
            values.append(fps)
        rates[group] = median(values)
        print(f'{group}: {values} -> median {rates[group]:.3f} FPS, {1000/rates[group]:.3f} ms/frame')
    target = 173.22 * 1.2
    print(f'target: {target:.3f} FPS, {1000/target:.3f} ms/frame, {int(settings[-1])/target:.3f} s')
    if args.after:
        print(f"change: {rates['after']/rates['before']-1:+.2%}; target reached: {rates['after'] >= target}")
        print('Matching totals do not prove identical detections. Check frame-level output separately.')


if __name__ == '__main__':
    main()
