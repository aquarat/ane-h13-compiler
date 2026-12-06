"""Link generated planar convolutions into one program."""
from routed_link import Region, Task, link_routed


def link_convolutions(programs):
    """Link a linear producer/consumer chain with the same checks as a DAG."""
    if not 2 <= len(programs) <= 65535:
        raise ValueError("invalid spatial task count")
    tasks = []
    source = Region("input")
    for i, program in enumerate(programs):
        if i and program[408:456] != programs[i - 1][360:408]:
            raise ValueError("intermediate layouts differ")
        target = Region("output" if i + 1 == len(programs) else str(i))
        tasks.append(Task(program, source, target))
        source = target
    return link_routed(tasks)[0]
