"""带非抢占核与端口预约的列表调度（graphschedule.mjs 的移植）。

方案只保存其获胜试验的起始 PRNG 状态，重放只需那一次试验。
"""
import math

from ._js import is_safe_int, is_integer, imul

INITIAL_SEED = 43212323
EPSILON_US = 1e-8


def valid_schedule(s):
    if s is None or (isinstance(s, dict) and s.get('policy') == 'fixed'):
        return True
    if not isinstance(s, dict):
        return False
    if s.get('policy') == 'search':
        trials = s.get('trials', 200)
        trials = 200 if trials is None else trials
        return is_safe_int(trials) and trials > 0
    seed = s.get('seed')
    return (s.get('policy') == 'priority' and is_safe_int(s.get('trial')) and s['trial'] > 0
            and is_integer(seed) and 0 <= seed <= 0xffffffff)


class RandomStream:
    __slots__ = ('state',)

    def __init__(self, seed):
        self.state = seed

    def next(self):
        self.state = (imul(self.state, 1664525) + 1013904223) & 0xFFFFFFFF
        return self.state / 4294967296


def priorities(trial, rng):
    """就绪任务按最早开始与剩余依赖链长度竞争；后续试验改变权重与种子扰动。"""
    noise = 0 if trial < 6 else rng.next() * 3
    launch = {1: 0, 2: 1, 3: 0.2}.get(trial)
    if launch is None:  # JS: [undefined, 0, 1, 0.2][trial] ?? rng.next() * 2
        launch = rng.next() * 2
    remaining = ((0.06 if trial == 4 else 0.5) if trial <= 4 else rng.next() * 0.1)
    block = 0 if trial <= 6 else rng.next() * 0.35
    wave = 0 if trial <= 6 else (rng.next() - 0.4) * 5
    return {'noise': noise, 'launch': launch, 'remaining': remaining, 'block': block, 'wave': wave}


def list_schedule(tasks, n_resources, tail, trial, rng):
    w = priorities(trial, rng)
    launch = w['launch']
    remaining_w, block_w, wave_w, noise_w = w['remaining'], w['block'], w['wave'], w['noise']
    free = [0.0] * n_resources
    n = len(tasks)
    earliest = [0.0] * n
    starts = [0.0] * n
    pending = [len(t['parents']) for t in tasks]
    ready = [i for i in range(n) if not pending[i]]
    end = 0
    for _ in range(n):
        best = math.inf
        index = -1
        start = 0
        for j, i in enumerate(ready):
            t = tasks[i]
            time = earliest[i]
            for r in t['resources']:
                fr = free[r]
                if fr > time:
                    time = fr
            score = (time * launch - tail[i] * remaining_w + t['block'] * block_w
                     + t['wave'] * wave_w + noise_w * rng.next())
            if score < best:
                best = score
                index = j
                start = time
        if index < 0:
            raise RuntimeError('No ready task in the decode schedule')
        i = ready[index]
        t = tasks[i]
        finish = start + t['duration']
        ready[index] = ready[-1]
        ready.pop()
        starts[i] = start
        for r in t['resources']:
            free[r] = finish
        for child in t['children']:
            if finish > earliest[child]:
                earliest[child] = finish
            pending[child] -= 1
            if pending[child] == 0:
                ready.append(child)
        if finish > end:
            end = finish
    return {'starts': starts, 'end': end}


def verify(tasks, n_resources, chosen):
    """独立核对所选时刻（含原顺序回退）。"""
    starts, end = chosen['starts'], chosen['end']
    free = [0.0] * n_resources
    by_start = sorted(range(len(tasks)), key=lambda i: starts[i])
    makespan = 0
    for i in by_start:
        task = tasks[i]
        start = starts[i]
        finish = start + task['duration']
        if not math.isfinite(finish) or task['duration'] < 0 or start < 0:
            raise RuntimeError('Invalid task time')
        for p in task['parents']:
            if starts[p] + tasks[p]['duration'] > start + EPSILON_US:
                raise RuntimeError('Decode dependency violation')
        if task['duration'] > 0:
            for r in task['resources']:
                if free[r] > start + EPSILON_US:
                    raise RuntimeError('Decode resource overlap')
                free[r] = finish
        makespan = max(makespan, finish)
    if abs(makespan - end) > EPSILON_US:
        raise RuntimeError('Decode completion time mismatch')


def choose_schedule(tasks, n_resources, fixed_us, request=None):
    if request is None:
        request = {'policy': 'fixed'}
    best = {'starts': [t['fixedStart'] for t in tasks], 'end': fixed_us}
    policy = {'policy': 'fixed'}
    trials = 0
    if request.get('policy') != 'fixed':
        tail = [0.0] * len(tasks)
        for i in range(len(tasks) - 1, -1, -1):
            longest = 0
            for child in tasks[i]['children']:
                longest = max(longest, tail[child])
            tail[i] = tasks[i]['duration'] + longest
        if request.get('policy') == 'priority':
            best = list_schedule(tasks, n_resources, tail, request['trial'], RandomStream(request['seed']))
            policy = dict(request)
            trials = 1
        else:
            rng = RandomStream(INITIAL_SEED)
            priorities(0, rng)  # 第 0 次试验保留原顺序基线
            trials = request.get('trials', 200)
            if trials is None:
                trials = 200
            for trial in range(1, trials + 1):
                seed = rng.state
                candidate = list_schedule(tasks, n_resources, tail, trial, rng)
                if candidate['end'] < best['end'] - EPSILON_US:
                    best = candidate
                    policy = {'policy': 'priority', 'trial': trial, 'seed': seed}
    verify(tasks, n_resources, best)
    out = dict(best)
    out['policy'] = policy
    out['scheduling'] = {'fixedUs': fixed_us, 'trials': trials, 'winnerTrial': policy.get('trial', 0),
                         'taskCount': len(tasks), 'verified': True}
    return out
