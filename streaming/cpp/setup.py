from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

setup(
    name="adacodec-me", version="0.1.0",
    ext_modules=[Pybind11Extension(
        "adacodec_me", ["adacodec_me.cpp"], cxx_std=17,
        extra_compile_args=["-O3", "-fopenmp"], extra_link_args=["-fopenmp"],
    )],
    cmdclass={"build_ext": build_ext},
)
