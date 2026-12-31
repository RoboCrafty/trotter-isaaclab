"""CMA-ES tuning of a per-joint gain and offset on top of a frozen policy, on the real robot.

Used by pi_policy.py (`--cma DIR`); not run on its own.

What is tuned: 12 numbers x in about [-1, 1], in servo order (pi_policy.NAMES):
    gain_j   = 1 + GAIN_SPAN * x_j            (0.65 ... 1.35)   multiplies the policy's joint target
    offset_j = OFFSET_DEG * x_(6 + j)         (+-2 deg)         added to it afterwards
The policy itself is untouched and doesn't know about the wrapper (its "last action" input stays the raw action).

A candidate is tried on 6 commands, each a separate trial: 1.5 s standing, then the command for TRIAL seconds.
    trial score (0..1) = time survived / TRIAL  x  (0.6 + 0.4 x exp(-(tilt rms / 12 deg)^2))
                         x (0.2 + 0.8 x yaw-rate achieved / commanded)   [turning trials only]
                         x 0.5                                           [if it fell]
A fall ends the trial; pi_policy.py goes limp, you put the robot back upright, and 3 s after it is upright the
next trial starts by itself. STOP (or a lost servo) throws the trial away and repeats it.
A candidate's fitness is the mean of its 6 scores. Every generation also evaluates the current mean (the centre
of the cloud) first, so you can see real progress through the noise.

Output in the --cma directory: trials.csv (every trial), generations.csv, state.pkl (resume with --cma-resume),
mean.json (current centre) and best.json (best mean so far). Run the result with `pi_policy.py ... --tune mean.json`.
"""

import csv
import json
import math
import os
import pickle
import time

import numpy as np

DIRECTIONS = [("forward", (1, 0, 0)), ("back", (-1, 0, 0)), ("left", (0, 1, 0)), ("right", (0, -1, 0)),
              ("turn_left", (0, 0, 1)), ("turn_right", (0, 0, -1))]
GAIN_SPAN, OFFSET_DEG = 0.35, 2.0
LOW_VOLTS = 6.5


def decode(x):
    """12 numbers -> (gain[6], offset_deg[6]) in servo order."""
    x = np.clip(np.asarray(x, dtype=float), -1.5, 1.5)
    return 1.0 + GAIN_SPAN * x[:6], OFFSET_DEG * x[6:]


def save_params(path, names, x, **extra):
    gain, offset = decode(x)
    with open(path, "w") as f:
        json.dump({"joints": list(names), "gain": gain.round(4).tolist(), "offset_deg": offset.round(3).tolist(),
                   "x": np.asarray(x).round(4).tolist(), **extra}, f, indent=1)


def load_params(path, names):
    with open(path) as f:
        d = json.load(f)
    if d["joints"] != list(names):
        raise ValueError(f"{path}: joints {d['joints']} != {list(names)}")
    return np.array(d["gain"]), np.array(d["offset_deg"])


class Tuner:
    def __init__(self, outdir, names, max_cmd, pop=16, trial_s=6.0, settle_s=1.5, level=0.7, sigma=0.3,
                 generations=4, seed=1, eval_mean=True, resume=False):
        import cma  # pip install cma (pure python, needs numpy)
        if not resume and os.path.isdir(outdir) and os.listdir(outdir):  # never mix with or overwrite an old run
            archive = f"{outdir.rstrip('/')}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
            os.rename(outdir, archive)
            print(f"CMA: {outdir} already had a run: moved to {archive}")
        os.makedirs(outdir, exist_ok=True)
        self.dir, self.names, self.max_cmd = outdir, names, np.array(max_cmd, dtype=float)
        self.trial_s, self.settle_s, self.level = trial_s, settle_s, level
        self.generations, self.eval_mean = generations, eval_mean
        self.state_path = os.path.join(outdir, "state.pkl")
        self.gen, self.best_fit, self.done, self.mid = 0, -1.0, False, None
        if resume and os.path.exists(self.state_path):
            with open(self.state_path, "rb") as f:
                d = pickle.load(f)
            self.es, self.gen, self.best_fit = pickle.loads(d["es"]), d["gen"], d["best_fit"]
            self.mid = d if d.get("queue") else None
            print(f"CMA: resumed in generation {self.gen + 1}" +
                  (f" at candidate {len(d['fit']) + 1}" if self.mid else ""))
        else:
            self.es = cma.CMAEvolutionStrategy(np.zeros(12), sigma, {
                "popsize": pop, "seed": seed, "bounds": [-1.5, 1.5], "verbose": -9})
        self.trials_file = open(os.path.join(outdir, "trials.csv"), "a", newline="")
        self.trials = csv.writer(self.trials_file)
        if self.trials_file.tell() == 0:
            self.trials.writerow(["time", "gen", "cand", "kind", "direction", "fell", "survived_s", "tilt_rms",
                                  "wz_mean", "volts_min", "score"])
        if self.gen >= generations:
            self.done = True
        elif self.mid:  # stopped part way through a generation: carry on with its next candidate
            self.xs, self.queue, self.fit = self.mid["xs"], self.mid["queue"], list(self.mid["fit"])
            self.ci, self.di, self.scores = len(self.fit), 0, []
            self._reset_trial()
        else:
            self._start_generation()

    def _save_state(self, mid):
        with open(self.state_path, "wb") as f:
            pickle.dump({"es": self.es.pickle_dumps(), "gen": self.gen, "best_fit": self.best_fit,
                         "queue": self.queue if mid else None, "xs": self.xs if mid else None,
                         "fit": self.fit if mid else None}, f)

    ##
    # Generations and candidates
    ##

    def _start_generation(self):
        self.xs = [np.array(x) for x in self.es.ask()]
        self.queue = ([("mean", np.array(self.es.mean))] if self.eval_mean else []) + [("sample", x) for x in self.xs]
        self.fit, self.ci, self.di, self.scores = [], 0, 0, []
        self._reset_trial()
        print(f"\nCMA generation {self.gen + 1}/{self.generations}: {len(self.queue)} candidates x "
              f"{len(DIRECTIONS)} trials of {self.trial_s:.0f} s")

    def _end_generation(self):
        n_mean = 1 if self.eval_mean else 0
        mean_fit = self.fit[0] if n_mean else float("nan")
        sample_fit = self.fit[n_mean:]
        self.es.tell(self.xs, [-f for f in sample_fit])
        self.gen += 1
        if n_mean and mean_fit > self.best_fit:
            self.best_fit = mean_fit
            save_params(os.path.join(self.dir, "best.json"), self.names, self.queue[0][1], fitness=mean_fit)
        save_params(os.path.join(self.dir, "mean.json"), self.names, self.es.mean, generation=self.gen)
        path = os.path.join(self.dir, "generations.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["gen", "mean_fitness", "sample_best", "sample_mean", "sample_worst", "sigma"])
            w.writerow([self.gen, round(mean_fit, 3), round(max(sample_fit), 3), round(float(np.mean(sample_fit)), 3),
                        round(min(sample_fit), 3), round(float(self.es.sigma), 3)])
        self._save_state(False)
        print(f"CMA generation {self.gen} done: centre {mean_fit:.2f}, samples best {max(sample_fit):.2f} "
              f"mean {np.mean(sample_fit):.2f} worst {min(sample_fit):.2f}. Centre saved to mean.json")
        if self.gen >= self.generations:
            self.done = True
            print(f"CMA finished. Best centre so far: best.json (fitness {self.best_fit:.2f}); latest: mean.json")
        else:
            self._start_generation()

    ##
    # Trials
    ##

    @property
    def params(self):
        return decode(self.queue[self.ci][1])

    def label(self):
        return (f"tuning g{self.gen + 1} cand {self.ci + 1}/{len(self.queue)} "
                f"({self.queue[self.ci][0]}) {DIRECTIONS[self.di][0]}")

    def _reset_trial(self):
        self.t0, self.n, self.tilt2, self.wz, self.vmin = None, 0, 0.0, 0.0, 99.0

    def tick(self, now, tilt, wz, volts):
        """Called every policy step: the command to send (zeros while settling or finished)."""
        zero = np.zeros(3)
        if self.done:
            return zero
        if self.t0 is None:
            self.t0 = now
            print(f"  {self.label()}")
        t = now - self.t0
        if t < self.settle_s:
            return zero
        self.n += 1
        self.tilt2 += tilt ** 2
        self.wz += wz
        self.vmin = min(self.vmin, volts)
        if t >= self.settle_s + self.trial_s:
            self._finish(False, self.trial_s)
            return zero
        return self.level * self.max_cmd * np.array(DIRECTIONS[self.di][1])

    def fall(self, now):
        """The robot fell during the trial."""
        if self.t0 is None:
            return
        # A fall while standing still counts too (survived 0 s): the policy's own bursts after a walk are exactly
        # what the gains and offsets should be tuned against. Only abort() (STOP, a lost servo) repeats a trial.
        self._finish(True, max(0.0, now - self.t0 - self.settle_s))

    def abort(self):
        """Throw the trial away (STOP pressed, servo lost): it is repeated."""
        self._reset_trial()

    def _finish(self, fell, survived):
        name, direction = DIRECTIONS[self.di]
        frac = min(survived / self.trial_s, 1.0)
        n = max(self.n, 1)
        tilt_rms, wz_mean = math.sqrt(self.tilt2 / n), self.wz / n
        score = frac * (0.6 + 0.4 * math.exp(-(tilt_rms / 12.0) ** 2))
        if direction[2]:
            cmd_wz = self.level * self.max_cmd[2]
            score *= 0.2 + 0.8 * min(max(wz_mean * direction[2] / cmd_wz, 0.0), 1.0)
        if fell:
            score *= 0.5
        kind = self.queue[self.ci][0]
        self.trials.writerow([time.strftime("%H:%M:%S"), self.gen + 1, self.ci, kind, name, int(fell),
                              round(survived, 2), round(tilt_rms, 2), round(wz_mean, 3), self.vmin, round(score, 3)])
        self.trials_file.flush()
        print(f"    {name}: {'FELL after %.1f s' % survived if fell else 'ok'}  tilt {tilt_rms:.1f}  "
              f"yaw {wz_mean:+.2f}  score {score:.2f}" + ("  LOW BATTERY" if self.vmin < LOW_VOLTS else ""))
        self.scores.append(score)
        self._reset_trial()
        self.di += 1
        if self.di == len(DIRECTIONS):
            fitness = float(np.mean(self.scores))
            print(f"  candidate {self.ci + 1}/{len(self.queue)} ({kind}) fitness {fitness:.2f}")
            self.fit.append(fitness)
            self.ci, self.di, self.scores = self.ci + 1, 0, []
            if self.ci == len(self.queue):
                self._end_generation()
            else:
                self._save_state(True)
