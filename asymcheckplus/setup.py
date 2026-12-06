from setuptools import setup, find_packages

setup(name='asymcheckplus_lib',
      version='2.0',
      description='Bandwidth-aware snapshots for AsymCheck',
      install_requires=['asymcheck_lib>=2.0'],
      author= 'Zhangqiang Ming',
      packages=find_packages()
  )
