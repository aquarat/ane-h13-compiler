# Scope and provenance

This is independent interoperability work. Apple did not sponsor, endorse
or review it. Apple, Neural Engine and Core ML are names of Apple products.
The implementation derives task settings from tensor geometry, published
interface descriptions and measured changes in accelerator behaviour. Some
fields were first identified by comparison with compiler output and then
verified by changing one setting and checking the result. The generator
writes its own descriptors; it does not require Apple's compiler, runtime,
firmware images or a library of captured programs.

The Linux driver accepts raw accelerator commands from a trusted,
privileged client. Qualification covers particular programs, models, board
and driver combinations; it does not establish stability on every M1
computer or make arbitrary programs safe to submit. Use the compiler's
validators and the driver's completion deadline. See [hardware
setup](docs/setup.md) for the test configuration and recovery boundary.

The [MIT license](LICENSE) applies to this project's software. It grants no
rights to third-party models, firmware, trademarks or datasets. In particular,
InsightFace's pretrained models are provided for non-commercial research
under their own terms. Obtain the weights and any additional rights directly
from the model provider.
