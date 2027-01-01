# The short version

Plain language. Same numbers as the paper, and the test suite checks the
paper's headline numbers against the data files.

## The problem

Small drones and rooftop wind turbines fly slowly, and slow air misbehaves.
A thin sheet of air near the wing lifts off the surface and curls into a
bubble. That bubble can add a lot of drag.

To find a good wing shape you have to try thousands of them. A real physics
solver is way too slow for that, so the field reaches for NeuralFoil
instead. It's a neural network that copies an older solver called XFoil, and
it answers in a fraction of a second. It also hands you a confidence score
with every answer.

Here's the thing. Nobody had checked it where it counts. Its one published
wind-tunnel comparison sits at a speed about ten times faster than a drone
flies. So could you trust it down in the slow regime where people actually
use it? And did that confidence score mean anything? Nobody knew.

## The test

Two wind tunnels. 94 airfoils. 9,130 measurements.

Plain airfoils from the first four volumes of the Illinois archive and from
an older Princeton data set, wherever their shape could be used, went head to
head with NeuralFoil's prediction at the exact same condition. Then XFoil itself got run at all 9,130 of those
points too. That part matters. NeuralFoil is a copy of XFoil, so its error
is really two errors stacked on top of each other: whatever XFoil gets
wrong, plus whatever goes missing in the copying. Running the original pulls
them apart.

Fifteen airfoils showed up in both tunnels. That's rarer than it sounds, and
it answers something no model can. How far apart do two careful experiments
land?

## What came back

NeuralFoil's drag is off by 11 to 12 percent on average, and about 8 percent
in a typical case. Lift is off by a few hundredths. Both tunnels say the
same thing. Down at the slowest speeds the drag error climbs to roughly 20
percent.

But almost none of that is the network's fault. XFoil misses the tunnels by
12 percent at those same points. NeuralFoil differs from XFoil by under 3
percent, and it actually lands a little closer to the measurements than
XFoil does. Odd, but it makes sense. Fit a network to hundreds of thousands
of XFoil runs and you smooth away some of XFoil's own scatter. So a bigger
network trained on more XFoil won't fix this. Better physics would.

Then there are the archives themselves. After assigning each Princeton polar
to one nearest-speed UIUC polar, their 1,241 unique matched points differ by
10.9 percent in drag (a 9.1 to 12.9 percent airfoil-cluster interval). This is
not pure tunnel repeatability: the models, recorded geometries, eras and data
reduction differ too. It is useful cross-archive context, not a hard ceiling on
what either facility could distinguish.

How good is a wind tunnel at agreeing with itself, though? Princeton took two
of its models down and ran them again. Same tunnel, same builder, second
mounting. Those repeats disagree with themselves by 3.7 percent. So there's a
ladder: 3.7 percent is one experiment repeating itself, 10.9 percent is the
cross-archive comparison, and 11.7 percent is the model. The model error is
three times the repeat noise floor, so it isn't hiding inside measurement
scatter. The larger archive gap also includes non-tunnel differences and must
not be treated as a reproducibility ceiling.

The confidence score turned out to be a drag warning and nothing else. High
confidence, drag error around 9 percent. Low confidence, around 32 percent.
Lift error? Ignores the score completely. And what the score is really
picking up on is where XFoil's physics falls apart, which is more than it
was built to do.

The error bars on errors and biases got two to five times wider once I counted airfoils instead
of data points, because a hundred readings off one wing aren't a hundred
independent facts. Everything survived that except one result. In the first
archive, the airfoils the model felt shakiest about were the ones it got
most wrong. In the second archive that just vanished. The data shows why.
Nearly every Princeton airfoil sits at high confidence, so there was no
spread left to measure.

There's a small formula now that does the job of the old lookup table. Give
it a prediction's confidence, speed, angle and camber and it tells you the
drag error to expect. It only ever got tested on airfoils it hadn't seen,
and it was trained on one tunnel then tested on the other. With whole
airfoils held out it beats a flat guess by 14 percent, and its 80 percent band really does cover 80 percent of
cases.

One more finding, and it's an easy one to miss. Some of what looks like
model error is build error. Princeton measured its models after building
them, and running NeuralFoil on the real shape instead of the drawing wipes
out about an eighth of the drag error. The wing in the tunnel was never quite
the wing on paper.

## So what does 11 percent actually cost you

A benchmark number is a scoreboard entry until somebody asks what it does to
a design. So I followed it.

Put that section into a hovering rotor. Two thirds of the power a rotor
spends in hover goes into pushing air downward, and no drag error can touch
that part. Only the third that fights the blade's own friction can move. So a
7 percent drag error on the section, which is what the model expects on this
particular blade, shows up as a 3 percent error in hover power. Diluted.

Then close the design loop, which is where it gets interesting. More power
means a bigger battery. A bigger battery means a heavier aircraft. A heavier
aircraft needs more thrust, which needs more power, which needs more battery.
Go round that loop until it settles. In a bad case, a section drag error of
19 percent, the hover power error is now 18 percent instead of 8. It more than
doubles.

And yet the take-off weight, which is the thing you were actually sizing,
moves less than the drag error did: about two thirds of a percent for every
percent of drag uncertainty. Payload and structure make up more than half of
the aircraft, and drag reaches the structure only through the total weight.

Both halves matter. Read only the weight number and you'd think the error was
harmless. Read only the doubling and you'd panic. In grams, for a 15.7 kg
aircraft, the measured drag uncertainty is worth about three and a half
kilograms of take-off mass. That is a number a design review can use.

One detail I liked. The least trustworthy part of a rotor blade turns out to
be the part closest to the hub, because that's where the air moves slowest,
and slow air is exactly where this model struggles. The tip is fine.

And hovering, it turns out, is the easy case. Fly the same rotor forward and
the friction share of the power climbs from 41 percent (this model puts hover
a little higher than the third above) to 68, because the
blade is doing less work pushing air down and more work dragging itself
through the air. The same drag error hurts 1.7 times as much at 14 metres per
second as it does hovering. Worse, that's close to the speed that keeps the
aircraft in the air longest. The speed you'd pick for endurance is almost the
speed where this uncertainty bites hardest.

## Can the error be fixed?

The natural next question is whether you can correct for it. The error leans
the same way in both tunnels: NeuralFoil's drag is too high at the slowest
speeds and a little too low at the fastest. So a small correction was taught
on one tunnel and used on the other.

It works, a little, and only one way round. Taught on the Illinois data and
used on Princeton's, on wings it never saw, it cuts the drag error from 11.1
percent to 9.9. Taught on Princeton and used on Illinois, 12.3 goes to 11.7,
and that gain can't be told apart from none. Pooled, 11.7 goes to 10.5. That's
about a tenth of the error, and nearly all of it is at the slow end, below
Re = 150,000. A first run looked better in both directions because the
teaching tunnel kept 15 wings that the other tunnel had also measured.

Then came six more ways of doing better, each written down with a prediction
before it was run. Adding the wing's shape made it worse from Illinois to
Princeton and hardly changed it the other way. So did adding NeuralFoil's own
confidence. Using the correction only at slow speeds helped one way and hurt
the other. Letting it bend more added a tenth of a
point. Feeding it NeuralFoil's own picture of the boundary layer helped a
little when the two tunnels were mixed and not reliably from one to the other.
A model for the size of the error, using the same picture, did no better than
the one already published.

The reason is in what's left. Nearly four fifths of the spread after the
correction is scatter inside a single run, the same wing at the same speed,
angle to angle. It isn't measurement noise, it isn't the wing's shape, and no
smooth curve of speed and lift reaches it. Going further probably needs
measurements that record where the flow actually changes over.

## The design side

On the design side, a wing tuned for a single condition posts a spectacular
number and falls apart everywhere else. The robust wing gives up half that
peak and holds five times the worst-case performance. And nudging the
optimizer to stay where NeuralFoil is confident costs about 2 percent.

## Credit where it's due

What's new here: the two-tunnel benchmark, and splitting the error into
XFoil's share and the network's. The experimental noise floor. Pulling build
error out of model error. Honest error bars with a fitted model behind them.
An actual measured meaning for that confidence score. And carrying the
measured error all the way through to take-off weight, so the benchmark says
what it costs instead of only what it is.

What isn't: the wing-shape math, NeuralFoil, XFoil, and the robust and
multi-objective optimization methods. Standard tools. Applied carefully, but
standard.

## Next

A third wind tunnel, one that documents its turbulence. A surrogate trained
on something better than XFoil at low speed. And the real test: print the
wings this pipeline designs, measure what actually comes off the printer,
and put them in a tunnel.
