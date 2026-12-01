"""Input files of the thermal tool: schemas, loader, canonical writer, derivations, checks.

Modules: ``graph_schema``, ``env_schema``, ``study_schema`` (frozen data classes in SI
units), ``load`` (JSON text to data classes plus findings), ``fmt`` (canonical layout),
``derive`` (masses, heat capacities, conductances, areas) and the ``validate*`` modules
(static rules of spec 5.14).
"""
