# Bursty Packet Loss Between Moving Robots: A Markov Chain Model Built from Data

Python code for my final report in the course *Stochastic Process and Application* at the University of Electronic Science and Technology of China (UESTC), December 2026.

Robots that work as a team share information over wireless links, and some messages are lost. Many methods assume that each message is lost independently, like a coin flip. This project tests that assumption on a simulated wireless link and compares it with Markov chain models.

## The models

- **M0, independent losses:** every packet has the same chance of being lost (1 parameter).
- **M1, two-state Markov chain:** the chance of a loss depends on whether the current packet was received (R) or lost (L). It has 2 parameters: *a* = P(next lost, given current received) and *b* = P(next received, given current lost).
- **M2, second-order chain:** the chance of a loss depends on the last two packets (4 parameters).

![The two-state Markov chain](fig1_chain.png)

## Main results

One simulated trace at a robot speed of 1.5 m/s, measured on the half of the data that was not used for fitting:

| Quantity | Data | M0 | M1 | M2 |
|---|---|---|---|---|
| Loss rate | 9.86% | 9.86% | 9.86% | 9.86% |
| Mean burst length (packets) | 1.42 | 1.11 | 1.42 | 1.42 |
| Mean gap between bursts (packets) | 13.0 | 10.1 | 13.0 | 13.0 |
| Outages of 50 ms or more per hour | 475 | 3 | 188 | 388 |

- The independent model gets the loss rate right but badly underestimates long outages.
- The two-state chain reproduces the loss rate, the mean burst length and the mean gap. The second-order chain comes closest to the data on long bursts.
- The memory of the link depends on the robot speed. It matters for slow robots, while at 5 m/s the independent model is good enough.

![Probability of k losses in a row](fig3_runs.png)

![Effect of robot speed](fig4_speed.png)

## How to run it

You need Python 3.

```
pip install -r requirements.txt
python markov_packet_loss.py
```

It takes well under a minute, prints the numbers used in the report and saves Figures 1 to 4 in the current folder. The random seeds are fixed, so every run gives the same numbers. Tested with Python 3.13, numpy 2.5, scipy 1.18 and matplotlib 3.11.

## Files

| File | What it is |
|---|---|
| `markov_packet_loss.py` | All the code: simulation, fitting, comparison and figures |
| `results.txt` | The printed output of one run |
| `fig1_chain.png` to `fig4_speed.png` | The four figures of the report |
| `requirements.txt` | The Python packages needed |

## About the data

The packet losses are simulated, not measured. The signal follows Clarke's model of a moving radio receiver (Rayleigh fading) at 2.4 GHz, with one packet every 10 ms. A packet counts as lost when the signal-to-noise ratio is below 5.2 dB. The same steps can be used on a measured trace once it is written as a sequence of 0 (received) and 1 (lost).

## Main sources

- E. N. Gilbert, "Capacity of a burst-noise channel," *Bell System Technical Journal*, vol. 39, no. 5, pp. 1253-1265, 1960.
- R. H. Clarke, "A statistical theory of mobile-radio reception," *Bell System Technical Journal*, vol. 47, no. 6, pp. 957-1000, 1968.
- M. Zorzi and R. R. Rao, "Energy efficiency of TCP in a local wireless environment," *Mobile Networks and Applications*, vol. 6, no. 3, pp. 265-278, 2001.
- S. M. Ross, *Introduction to Probability Models*, 9th ed. Academic Press, 2007.
