
import random
from dataclasses import dataclass, field


@dataclass
class Task:
    task_id: int
    cpu_required: int
    memory_required: int
    duration: int
    deadline: int
    remaining_time: int = 0
    start_time: int = -1
    completion_time: int = -1

    def __post_init__(self):
        self.remaining_time = self.duration


@dataclass
class VirtualMachine:
    name: str
    cpu_capacity: int
    memory_capacity: int
    cpu_used: int = 0
    memory_used: int = 0
    running_tasks: list = field(default_factory=list)

    def can_allocate(self, task):
        return (
            self.cpu_used + task.cpu_required <= self.cpu_capacity
            and
            self.memory_used + task.memory_required <= self.memory_capacity
        )

    def allocate(self, task, current_time):
        if not self.can_allocate(task):
            return False

        self.cpu_used += task.cpu_required
        self.memory_used += task.memory_required

        task.start_time = current_time
        self.running_tasks.append(task)

        return True

    def release(self, task):
        self.cpu_used -= task.cpu_required
        self.memory_used -= task.memory_required


class CloudSimulator:

    def __init__(self, seed=42, number_of_tasks=30):
        self.seed = seed
        self.number_of_tasks = number_of_tasks
        self.random = random.Random(seed)

        self.vm_config = [
            ("VM-1", 8, 16),
            ("VM-2", 12, 24),
            ("VM-3", 16, 32)
        ]

        self.reset()

    def reset(self):

        self.time = 0
        self.tasks = []

        self.vms = [
            VirtualMachine(name, cpu, memory)
            for name, cpu, memory in self.vm_config
        ]

        self.completed_tasks = []
        self.rejected_tasks = []
        self.sla_violations = 0
        self.rewarded_sla_task_ids = set()

        self.cpu_utilization_sum = 0.0
        self.memory_utilization_sum = 0.0
        self.total_reward = 0.0

        self.tasks = self.generate_tasks()

        self.task_index = 0
        self.total_tasks = len(self.tasks)

        return self.get_state()

    def generate_tasks(self):

        tasks = []

        for task_id in range(1, self.number_of_tasks + 1):

            task = Task(
                task_id=task_id,
                cpu_required=self.random.randint(1, 8),
                memory_required=self.random.randint(1, 16),
                duration=self.random.randint(1, 5),
                deadline=self.random.randint(5, 15)
            )

            tasks.append(task)

        return tasks

    def get_state(self):

        if self.task_index >= self.total_tasks:
            return None

        task = self.tasks[self.task_index]

        state = [
            task.cpu_required // 2,
            task.memory_required // 4,
            task.duration,
            task.deadline // 5
        ]

        for vm in self.vms:

            cpu_usage = int(
                (vm.cpu_used / vm.cpu_capacity) * 4
            )

            memory_usage = int(
                (vm.memory_used / vm.memory_capacity) * 4
            )

            state.extend([
                min(cpu_usage, 3),
                min(memory_usage, 3)
            ])

        return tuple(state)

    def advance_time(self):

        total_cpu_capacity = sum(
            vm.cpu_capacity for vm in self.vms
        )

        total_memory_capacity = sum(
            vm.memory_capacity for vm in self.vms
        )

        used_cpu = sum(vm.cpu_used for vm in self.vms)
        used_memory = sum(vm.memory_used for vm in self.vms)

        self.cpu_utilization_sum += (
            used_cpu / total_cpu_capacity
        ) * 100

        self.memory_utilization_sum += (
            used_memory / total_memory_capacity
        ) * 100

        self.time += 1

        for vm in self.vms:

            finished_tasks = []

            for task in vm.running_tasks:

                task.remaining_time -= 1

                if task.remaining_time <= 0:

                    task.completion_time = self.time
                    finished_tasks.append(task)

                    self.completed_tasks.append(task)

                    if task.completion_time > task.deadline:
                        self.sla_violations += 1

            for task in finished_tasks:
                vm.release(task)
                vm.running_tasks.remove(task)

    def step(self, action):

        if self.task_index >= self.total_tasks:
            return None, 0.0, True, {"message": "Simulation finished"}

        task = self.tasks[self.task_index]
        selected_vm = self.vms[action]

        reward = 0.0

        if selected_vm.allocate(task, self.time):

            reward = 10.0

            utilization_bonus = (
                task.cpu_required / selected_vm.cpu_capacity
                + task.memory_required / selected_vm.memory_capacity
            )

            reward += utilization_bonus

        else:

            self.rejected_tasks.append(task)
            reward = -10.0

        self.total_reward += reward

        self.task_index += 1

        self.advance_time()

        # Apply SLA penalties only once per task.
        for completed_task in self.completed_tasks:

            if (
                completed_task.completion_time > completed_task.deadline
                and completed_task.task_id not in self.rewarded_sla_task_ids
            ):

                reward -= 10.0
                self.total_reward -= 10.0

                self.rewarded_sla_task_ids.add(
                    completed_task.task_id
                )

        done = self.task_index >= self.total_tasks

        # Finish any tasks still running after the final assignment.
        if done:

            while any(vm.running_tasks for vm in self.vms):
                self.advance_time()

            for completed_task in self.completed_tasks:

                if (
                    completed_task.completion_time > completed_task.deadline
                    and completed_task.task_id not in self.rewarded_sla_task_ids
                ):

                    reward -= 10.0
                    self.total_reward -= 10.0

                    self.rewarded_sla_task_ids.add(
                        completed_task.task_id
                    )

        next_state = None if done else self.get_state()

        info = {
            "task_id": task.task_id,
            "accepted": task not in self.rejected_tasks,
            "vm": selected_vm.name,
            "time": self.time
        }

        return next_state, reward, done, info

    def get_metrics(self):

        completed = len(self.completed_tasks)
        rejected = len(self.rejected_tasks)

        elapsed_time = max(self.time, 1)

        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": completed,
            "rejected_tasks": rejected,
            "completion_rate": (
                completed / self.total_tasks * 100
                if self.total_tasks else 0
            ),
            "rejection_rate": (
                rejected / self.total_tasks * 100
                if self.total_tasks else 0
            ),
            "sla_violations": self.sla_violations,
            "sla_violation_rate": (
                self.sla_violations / self.total_tasks * 100
                if self.total_tasks else 0
            ),
            "average_execution_time": (
                sum(
                    task.completion_time - task.start_time
                    for task in self.completed_tasks
                ) / completed
                if completed else 0
            ),
            "average_cpu_utilization": (
                self.cpu_utilization_sum / elapsed_time
            ),
            "average_memory_utilization": (
                self.memory_utilization_sum / elapsed_time
            ),
            "total_simulation_time": self.time,
            "total_reward": self.total_reward
        }
