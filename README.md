# Quantwalk

Quantwalk is a daily, single-instrument research engine. It compares return forecasts under a shared, executable timing convention and writes an audit trail for every out-of-sample decision.

## Build journal

1. Define the research contract and initialize a private repository. A completed bar supplies the signal. Entry is the next observed open and exit is the open one bar later. The training set can contain only labels settled before the first test decision date. Research runs use a fixed model roster and parameters.
