import numpy as np
import matplotlib.pyplot as plt
import math
import random
import time
from collections import deque

taskSpecs = [
    (2,  25, 2, "A", "Mu"),
    (2,  25, 2, "B", "Var"),
    (4,  25, 2, "C", "Corr"),
    (5,  20, 2, "D", "Fourier"),
    (10, 15, 2, "E", "Kalman"),
    (15, 10, 2, "F", "MCTree"),
]

def mkTask(spec):
    (time_mu, lifetime, time_s, letter, name) = spec
    return {
        "spec": spec,
        "worktime": max(1, random.gauss(time_mu,  time_s)),
        "lifetime": max(1, random.gauss(lifetime, time_s)),
    }

def getNewTasks(times, t):
    if len(times) == 0: return ([], [])

    splitIndex = 0
    for i, tt in enumerate(times):
        if tt > t: break
        splitIndex = i + 1

    begin = times[0:splitIndex]
    times = times[splitIndex:]

    newTasks = [ mkTask(random.choice(taskSpecs)) for _ in begin ]
    return (newTasks, times)

def workOnTasks(cpus, worklist, tasks, dt):
    for power, task in zip(cpus, worklist):
        if task == None: continue
        task["worktime"] -= dt * power

    tasks.extend([ task for task in worklist if task is not None ])

    finishedTasks  = [ t for t in tasks if t["worktime"] <= 0 ]
    remainingTasks = [ t for t in tasks if t["worktime"]  > 0 ]
    tasks = list(remainingTasks)
    print(f"FINISHED {len(list(finishedTasks))}")

    for task in tasks:
        task["lifetime"] -= dt

    expiredTasks   = [ t for t in tasks if t["lifetime"] <= 0 ]
    survivingTasks = [ t for t in tasks if t["lifetime"]  > 0 and t not in worklist ]
    print(f"EXPIRED {len(list(expiredTasks))}")
    tasks = deque(survivingTasks)

    worklist = [ None if task in finishedTasks or task in expiredTasks else task for task in worklist ]

    return (worklist, tasks)

def printWorklist(worklist, tasks):
    for task in worklist:
        if task is None:
            print("-")
            continue
        print(f"{task["spec"][3]} W{task["worktime"]:.2f} L{task["lifetime"]:.2f}")
    print(f"... {len(tasks)} waiting")

def padWorklist(worklist, n):
    for _ in range(n - len(worklist)):
        worklist.append(None)

def main():

    ls = np.linspace(0.1, 1.5, 20)
    k = 3

    intervals = np.random.gamma(shape = k, scale = 1 / (0.3 * k), size = 100)
    times = np.cumsum(intervals)

    tasks = deque([])

    t = 0
    dt = 1

    cpus = [ 1, 1, 1, 1 ]
    worklist = [ None for _ in cpus ]

    while True:
        print(f"t = {t:5}")
        print()

        worklist, tasks = workOnTasks(cpus, worklist, tasks, dt)

        newTasks, times = getNewTasks(times, t)
        tasks.extend(newTasks)
        print(f"QUEUED {len(newTasks)}")
        print()

        tasks.extend([ t for t in worklist if t is not None ])
        worklist = sorted(tasks, key = lambda task: task["lifetime"])[:len(cpus)]
        for task in worklist: tasks.remove(task)
        padWorklist(worklist, len(cpus))
        random.shuffle(worklist)

        t += dt
        printWorklist(worklist, tasks)
        print("=====================")
        time.sleep(1)



    print("Hello, World!")

main()
