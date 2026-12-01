import numpy as np
import matplotlib.pyplot as plt
import math
import random
import time
from collections import deque

def mkTask(spec):
    (time_mu, lifetime, time_s, letter, name) = spec
    return {
        "spec": spec,
        "worktime": random.gauss(time_mu, time_s),
        "lifetime": random.gauss(lifetime, time_s),
    }

def main():
    taskSpecs = [
        (2,  25, 2, "A", "Mu"),
        (2,  25, 2, "B", "Var"),
        (4,  25, 2, "C", "Corr"),
        (5,  20, 2, "D", "Fourier"),
        (10, 15, 2, "E", "Kalman"),
        (15, 10, 2, "F", "MCTree"),
    ]

    ls = np.linspace(0.1, 1.5, 20)
    k = 3

    intervals = np.random.gamma(shape = k, scale = 1 / (0.3 * k), size = 100)
    times = np.cumsum(intervals)

    tasks = deque([])

    t = 0
    while True:
        print(f"t = {t:5}")
        print()
        for cpu in range(min(4, len(tasks))):
            task = tasks[cpu]
            task["worktime"] -= 1

        finishedTasks  = filter(lambda task: task["worktime"] <= 0, tasks)
        remainingTasks = filter(lambda task: task["worktime"]  > 0, tasks)
        tasks = list(remainingTasks)
        print(f"FINISHED {len(list(finishedTasks))}")

        for task in tasks:
            task["lifetime"] -= 1

        expiredTasks   = filter(lambda task: task["lifetime"] <= 0, tasks)
        survivingTasks = filter(lambda task: task["lifetime"]  > 0, tasks)
        print(f"EXPIRED {len(list(expiredTasks))}")
        tasks = survivingTasks
        tasks = deque(tasks)

        if len(tasks) > 0:
            movedTask = tasks.pop()
            tasks.appendleft(movedTask)


        splitIndex = 0
        for i, tt in enumerate(times):
            if tt > t: break
            splitIndex = i + 1

        begin = times[0:splitIndex]
        times = times[splitIndex:]

        newTasks = [ mkTask(random.choice(taskSpecs)) for _ in begin ]
        print(f"QUEUED {len(newTasks)}")
        print()
        tasks.extend(newTasks)

        t += 1
        for task in tasks:
            print(f"{task["spec"][3]} W{task["worktime"]:.2f} L{task["lifetime"]:.2f}")
        print("=====================")
        time.sleep(1)



    print("Hello, World!")

main()
