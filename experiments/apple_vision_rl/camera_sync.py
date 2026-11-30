"""Match fresh sensor frames without requiring the latest messages to arrive together."""


def closest_frame(frames, stamp, tolerance, *, after=-1):
    eligible = ((t, frame) for t, frame in frames if t > after and abs(t-stamp) <= tolerance)
    return min(eligible, key=lambda item: (abs(item[0]-stamp), -item[0]), default=None)


def fresh_pair(rgb_frames, depth_frames, after, *, max_skew=25_000_000, match_depth=None):
    for stamp, depth in sorted(depth_frames, key=lambda row: row[0], reverse=True):
        if stamp <= after:
            break
        color = closest_frame(rgb_frames, stamp, max_skew, after=after)
        if color is not None and (match_depth is None or match_depth(stamp)):
            return color[1], depth, stamp
    return None
