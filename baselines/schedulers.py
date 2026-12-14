
import random


class FirstFitScheduler:

    def choose_action(self, state, env):
        for index, vm in enumerate(env.vms):
            task = env.tasks[env.task_index]

            if vm.can_allocate(task):
                return index

        return 0


class RoundRobinScheduler:

    def __init__(self):
        self.current_vm = 0

    def choose_action(self, state, env):
        action = self.current_vm
        self.current_vm = (self.current_vm + 1) % len(env.vms)
        return action


class RandomScheduler:

    def __init__(self, seed=42):
        self.random = random.Random(seed)

    def choose_action(self, state, env):
        return self.random.randrange(len(env.vms))
