BioMonteCarlo
=============

.. image:: https://raw.githubusercontent.com/MartinPdeS/BioMonteCarlo/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: BioMonteCarlo logo
   :width: 100%

.. image:: https://raw.githubusercontent.com/MartinPdeS/BioMonteCarlo/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: BioMonteCarlo logo
   :width: 100%

Monte Carlo photon transport in layered scattering media.

Trace photon packets through layers with specified refractive indices, scattering and
absorption coefficients, and scattering anisotropy. Examine where photons deposit
energy as they traverse the stack.

|mps-docs|

Installation
------------

Requires Python ``>=3.11``.


For an editable source installation:

.. code-block:: bash

   git clone https://github.com/MartinPdeS/BioMonteCarlo.git
   cd BioMonteCarlo
   python -m pip install -e .

Map absorption in a layered medium
----------------------------------

Analyze a layered simulation

.. code-block:: python

   #!/usr/bin/env python
   # -*- coding: utf-8; py-indent-offset:4 -*-

   from BioMonteCarlo.mesh import LayeredMesh
   from BioMonteCarlo.simulation import MonteCarloSimulator
   from BioMonteCarlo.analysis import Analysis

   # Example usage
   layer_boundaries = [0, 1.5, 3.0]

   mesh = LayeredMesh()

   mesh.add_layer(0, n=1.0, mu_s=10, mu_a=0.1, g=0.9)

   mesh.add_layer(1.5, n=1.33, mu_s=5, mu_a=0.1, g=0.9)

   mesh.add_layer(3.0, n=1.57, mu_s=5, mu_a=0.1, g=0.9)

   mesh.add_layer(5, n=1.4, mu_s=10, mu_a=0, g=0.9)

   mesh.add_layer(15, n=1.4, mu_s=10, mu_a=.1, g=0.9)

   simulator = MonteCarloSimulator(mesh, 30_000, initial_photon_direction=[0, 0, 1])
   simulator.run()

   analysis = Analysis(simulator)

   # To plot the absorption profile
   # analysis.absorption_profile()

   # To calculate and print the reflection and transmission rates
   # analysis.reflection_transmission()

   # To plot the distribution of penetration depths
   # analysis.penetration_depth_distribution()

   # %%
   analysis.plot_layered_absorption_map()
   # -

`View the example source <https://github.com/MartinPdeS/BioMonteCarlo/blob/HEAD/docs/examples/example_1.py>`__.

Documentation
-------------

Use the `BioMonteCarlo documentation <https://biomontecarlo.readthedocs.io/>`__ to work through
examples and look up the inputs and return values of individual functions.

License
-------

Read the `BioMonteCarlo license <https://github.com/MartinPdeS/BioMonteCarlo/blob/HEAD/LICENSE>`__.


.. |mps-docs| image:: https://img.shields.io/badge/Docs-read-282D35?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs&color=505E70
   :height: 22px
   :alt: Documentation
   :target: https://biomontecarlo.readthedocs.io/
