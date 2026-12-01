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

    wt = max(1, random.gauss(time_mu,  time_s))
    lt = max(1, random.gauss(lifetime, time_s))
    if lt <= wt: lt += 10

    return {
        "spec": spec,
        "worktime": wt,
        "lifetime": lt,
        "actualtime": 0,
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
        task["actualtime"] += dt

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

    return (worklist, tasks, finishedTasks, expiredTasks)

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

def simulate(cpus, times):
    frame_enqueued = []
    frame_finished = []
    frame_expired = []
    frame_idle = []
    frame_queue = []
    frame_cpus = [ [] for _ in cpus ]
    finishTimes = []

    tasks = deque([])
    t = 0
    dt = 1
    worklist = [ None for _ in cpus ]

    while True:
        if len(times) <= 0 and len(tasks) <= 0 and not any(worklist): break

        print(f"t = {t:5}")
        print()

        worklist, tasks, finishedTasks, expiredTasks = workOnTasks(cpus, worklist, tasks, dt)
        finishTimes.extend([ task["actualtime"] for task in finishedTasks ])

        newTasks, times = getNewTasks(times, t)
        tasks.extend(newTasks)
        print(f"ENQUEUED {len(newTasks)}")
        print()

        tasks.extend([ t for t in worklist if t is not None ])
        worklist = sorted(tasks, key = lambda task: task["lifetime"])[:len(cpus)]
        for task in worklist: tasks.remove(task)
        padWorklist(worklist, len(cpus))
        random.shuffle(worklist)

        t += dt
        printWorklist(worklist, tasks)
        print("=====================")

        frame_enqueued.append(len(newTasks))
        frame_finished.append(len(finishedTasks))
        frame_expired.append(len(expiredTasks))
        frame_queue.append(len(tasks) + len([None for task in worklist if task is not None]))
        frame_idle.append(len([ None for task in worklist if task is None ]))

        for i, task in enumerate(worklist):
            frame_cpus[i].append(task is not None)


        # time.sleep(1)

    return {
        "enqueued": frame_enqueued,
        "finished": frame_finished,
        "expired":  frame_expired,
        "idle":     frame_idle,
        "queue":    frame_queue,
        "cpus":     frame_cpus,
        "finishTimes": finishTimes,
    }

def genTimes(intensity, size):
    k = 3
    intervals = np.random.gamma(shape = k, scale = 1 / (intensity * k), size = size)
    return np.cumsum(intervals)


def main():
    ls = np.linspace(0.1, 1.5, 50)

    if False:
        times = genTimes(1, 1000)
        cpus = [ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 ]

        frame = simulate(cpus, times)

        plt.plot(np.cumsum(frame["enqueued"]), label = "Enqueued")
        plt.plot(np.cumsum(frame["finished"]), label = "Finished")
        plt.plot(np.cumsum(frame["expired"]),  label = "Expired")
        plt.plot(frame["queue"],               label = "Queue")
        plt.plot(frame["idle"],                label = "Idle")
        plt.legend()
        plt.show()

        for cpu in range(len(cpus)):
            plt.broken_barh([ (i, 1) for i, active in enumerate(frame["cpus"][cpu]) if active ], (cpu, 1))
        plt.show()


    if True:
        avg_queue = []
        avg_idle = []
        avg_finish = []
        total_finished = []
        total_expired = []
        for l in ls:
            times = genTimes(l, 1000)
            cpus = [ 1, 1, 1, 1, 1 ]

            frame = simulate(cpus, times)

            avg_queue.append(np.average(frame["queue"]))
            avg_idle.append(np.average(frame["idle"]))
            avg_finish.append(np.average(frame["finishTimes"]))
            total_finished.append(np.sum(frame["finished"]))
            total_expired.append(np.sum(frame["expired"]))

        plt.plot(ls, avg_queue, label = "Queue")
        plt.plot(ls, avg_idle,  label = "Idle")
        plt.plot(ls, avg_finish,label = "Finish")
        plt.legend()
        plt.show()

        plt.plot(ls, total_finished, label = "Finished")
        plt.plot(ls, total_expired,  label = "Expired")
        plt.legend()
        plt.show()


    if True:
        cores = list(range(1, 16 + 1))

        avg_queue = []
        avg_idle = []
        avg_finish = []
        total_finished = []
        total_expired = []
        for c in cores:
            times = genTimes(1.0, 1000)
            cpus = [ 1 for i in range(c) ]

            frame = simulate(cpus, times)

            avg_queue.append(np.average(frame["queue"]))
            avg_idle.append(np.average(frame["idle"]))
            avg_finish.append(np.average(frame["finishTimes"]))
            total_finished.append(np.sum(frame["finished"]))
            total_expired.append(np.sum(frame["expired"]))

        plt.plot(cores, avg_queue, label = "Queue")
        plt.plot(cores, avg_idle,  label = "Idle")
        plt.plot(cores, avg_finish,label = "Finish")
        plt.legend()
        plt.show()

        plt.plot(cores, total_finished, label = "Finished")
        plt.plot(cores, total_expired,  label = "Expired")
        plt.legend()
        plt.show()


    if True:
        configs = [
            [ 1.00, 1.00, 1.00, 1.00, 1.00, 1.00 ],
            [ 0.75, 0.75, 1.00, 1.00, 1.25, 1.25 ],
            [ 0.25, 0.50, 0.75, 1.25, 1.50, 1.75 ],
            [ 6 ],
            [ 3, 3 ],
            [ 2, 2, 2 ],
        ]

        avg_queue = []
        avg_idle = []
        avg_finish = []
        total_finished = []
        total_expired = []
        for cpus in configs:
            times = genTimes(1.0, 10000)
            frame = simulate(cpus, times)

            avg_queue.append(np.average(frame["queue"]))
            avg_idle.append(np.average(frame["idle"]))
            avg_finish.append(np.average(frame["finishTimes"]))
            total_finished.append(np.sum(frame["finished"]))
            total_expired.append(np.sum(frame["expired"]))

        xs = [ "1x6", "1x6 avg", "1x6 avg freaky", "6x1", "3x2", "2x3" ]
        plt.plot(xs, avg_queue, label = "Queue")
        plt.plot(xs, avg_idle,  label = "Idle")
        plt.plot(xs, avg_finish,label = "Finish")
        plt.legend()
        plt.show()

        plt.plot(xs, total_finished, label = "Finished")
        plt.plot(xs, total_expired,  label = "Expired")
        plt.legend()
        plt.show()



    print("Hello, World!")

main()
