"""Tabular Q-learning agent for the Axelrod Tournament Lab.

Modules:
    field      the 48 tournament strategies, in the app's catalogue order
    mauk       Fred Mauk's K78R (Graaskamp's GRASR), which axelrod lacks
    agent      state encoding, the frozen Q-table player and its JS export
    train      Q-learning against the field
    evaluate   head-to-head scores and full tournaments with the agent
    transforms z-transforms, matchup poles, Laplace view, move spectra
    report     the separate HTML report with the lookup table
"""
