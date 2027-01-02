# Limitations

[English](limitations.md) · [简体中文](limitations.zh-CN.md)

- **One GPU.** No multi-GPU and no multi-node. A simulation has to fit on a single card;
  `install()` refuses anything above 80 M cells by default, and `install(max_cells=...)` moves that
  ceiling.
- **OpenEM's own objects cover most of what the solver can run, not all of it.** Class names, field
  names, units and defaults are those of Tidy3D's documented interface, with these gaps and
  differences:
  - a `TriangleMesh` is exact in cells that one flat facet cuts; cells where facets meet at an angle
    take longer, which one notices on a fine grid: 3 s for a ball of 1,280 triangles that is 40
    cells across, 21 s at 200 cells;
  - `ModeSpec(angle_rotation=True)` and the corner finder settings `distance_threshold` and
    `corner_rounding_collapse_extent` are refused;
  - some defaults differ, so that a grid or a set of modes does not change without a word:
    `AutoGrid.min_steps_per_sim_size` is None (10 in Tidy3D), and `ModeSpec.track_freq` is None,
    which takes the value of its `sort_spec`;
  - a `RunTimeSpec` takes the highest refractive index of the simulation, as its documentation says;
    Tidy3D 2.12 takes a mean, so its run is shorter when there are structures;
  - a line through the corners of a thin conducting sheet, which a `LayerRefinementSpec` asks for,
    takes the place of the rule that lets the sheet act as wide as it is drawn
    (`corner_snapping=False` keeps that rule);
  - `em.material_library` has 27 of the 59 materials: graphene and those with a published formula,
    which equal the entries of the same name to 2e-9 (silicon 6e-5). Fits to measured tables are not
    repeated; any `PoleResidue` can be written with its poles.
- **Not simulated:** heat, charge transport in semiconductors and eigenmode expansion. Refused, for a
  `td.Simulation` too: monitors of the fields on the surface of a metal, terminal modes of a
  transmission line and the automatic search for the paths of its voltage and current, and a plane
  wave of a fixed angle beside another source, a monitor in time, an absorber, a conductor with a
  loss, or a medium that is fully anisotropic, nonlinear or modulated.
- **The mode solver of `openem.em`** takes media with a diagonal permittivity; against Tidy3D's, the
  effective index of straight waveguides agrees to 6e-11 on the same grid and that of bent ones to
  3e-3 to 8e-3 at cells of 20 nm, and a waveguide that crosses the plane at an angle converges at
  first order.
- **The low end of a very wide band.** In a band from 1 MHz to 10 GHz the pulse hardly contains the lowest
  frequencies. OpenEM adds what the run did not record, estimates how far off the S-parameters are, and says
  from which frequency on that is less than 0.01. It is an estimate, not a bound: in 4 of 13 cases held
  against a longer run it was too low, by about a factor of 2. Below that frequency, solve a band of its own:
  the note gives its start, its end and how long that run has to be at least. The note is too careful with
  loads that discharge slowly: for 10 nF behind 50 ohm it says 100 MHz, while S is good from 5 MHz on. A
  discharge that takes longer than some tens of microseconds cannot be told from the rounding of single
  precision. The note also always comes where the pulse has less than 4e-5 of its largest spectrum, even when
  S is right. With a strong pulse, too, the lowest frequencies are the least exact ones when their period is
  longer than the run: on a transition between two lines S11 was off by 0.0009 at 0.1 GHz. A smaller
  `run.shutoff` helps.
- **A wave port on an open line stands for the line between the walls of its window.** The mode of a
  microstrip or a coplanar line is solved in a window with conducting walls. The field beyond them is left
  out, and the impedance that the port refers to is that of a line with these walls: for a strip 3 mm wide
  on 1.6 mm of FR4 49.5 ohm in a window of 27 by 9 mm, 50.1 in 36 by 14, and 50.5 in the open. With a load
  of 50 ohm at its end the port read 0.007 where the line in the open gives 0.005. Behind the port the field
  changes from that of the window to that of the open line, so S21 of a straight line is a little low though
  no power is lost: by 1 % for a strip of 3 mm on 1.5 mm in a window of 9 by 5 mm, 0.5 % in 15 by 8 and 0.2 %
  in 24 by 12. The power that counts as sent in is too small for the same reason, by up to 7, 3 and 1 %, which
  a gain or an efficiency takes over. The reflection of these lines, which send nothing back, read 0.004 at
  most from 0.1 GHz on. Make the window eight times as wide as the strip where that matters. Ports in
  closed guides and cables have no such error.
- **Magnetic media** are refused where a part of the program takes the medium for a dielectric one:
  plane waves, beams and boxes of incident waves that start in them, far fields through them, layered
  media with a fixed angle, and gradients. A permeability that depends on the frequency and a ferrite
  cannot run into a perfectly matched layer (an `Absorber` takes them). Modes are solved in media with
  a permeability and refused in a plane with a ferrite. The static field of a ferrite lies along x, y
  or z and is the same in the whole body; it is not computed from the magnet outside.
- **Gradients of a simulation made with `openem.em`** are the slope of the number that the simulation
  returns on its grid, and agree with central differences to about 0.1 %. Perfect conductors that move
  need the conformal treatment and come to 1 %; so do media with a permittivity tensor. Refused are
  objectives of recorded time signals, metal sheets and staircased conductors that move, the shape of
  a body with a tensor, magneto-optic entries, media that are nonlinear or vary in time, and plane
  waves of a fixed angle. Two things are held fixed: the profile of a mode source or monitor, so
  nothing on its plane may change, and the strength of an absorbing layer, which OpenEM sets from the
  mean permittivity inside it. For a structure that runs into the layer the second one costs 2e-4 of
  the derivative with 12 layers and up to 1 % with 8.
- **Gradients for Tidy3D scripts** take the shape derivative from Tidy3D's own surface integral by
  default. It comes near the slope over whole cells (1 to 12 % off for a block on a waveguide), and is
  far from the slope at the point, where the objective has a ripple with the period of one cell
  (features of a few cells: 0.6 to 1.5 times the central difference, and more for small entries).
  `OPENEM_SHAPEGRAD=eps` differentiates the averaged permittivity instead, which gives the slope at the
  point; it came within 2 % of the largest derivative in all test cases, and is the one to use for a
  structure that reaches an absorbing layer. With planes of symmetry it also counts the mirror
  image of a structure that is drawn on one side, which moves with it; the surface integral does
  not, and gives half of the slope for each such plane.
- **For a `td.Simulation`, the grid comes from the Tidy3D client**, as described at the top, and so do
  the materials when `tidy3d-extras` is installed and licensed. Without it OpenEM averages the
  permittivity itself (`OPENEM_SUBPIXEL=extras` or `native` forces either one). The two agree closely
  but not bit for bit: on the waveguide of the tutorial the effective index is 2.3900 with the add-on
  and 2.3884 with OpenEM's averaging, against 2.5775 staircased. Between two waveguides only two to
  four cells apart the grid itself is too coarse: in two couplers of the example library the strength
  of the coupling is off by 2 % to 11 % with either averaging, and not by the same amount (table in
  [`docs/chat.md`](chat.md)), so refine the gap before using such a number. The surface
  of a medium that varies in space is staircased unless the medium says `subpixel=True`, as in Tidy3D.
  `ContourPathAveraging` is taken as `PolarizedAveraging`, with a remark.
- **Conductors are staircased unless the conformal treatment is switched on**, and that treatment covers
  conductors with a volume only: metal sheets stay as they are. For a `td.Simulation` it is switched on
  by `OPENEM_PEC=conformal`, for a metal with a loss only where its `SurfaceImpedance` has a
  `timestep_reduction` (0.3 is what it takes).
- **With subpixel averaging off, a field sample lying exactly on an interface is assigned differently
  from Tidy3D's solver.** OpenEM rasterizes such simulations with tidy3d's point sampling (it pins the client's
  local-subpixel switch off, so the result does not depend on whether `tidy3d-extras` is installed); the
  solver of Tidy3D assigns the sample to the structure. For a 0.3 µm slab whose faces sit exactly on a 25 nm
  grid that gives T = 0.827 in OpenEM and 0.720 in Tidy3D (the thin-film value is 0.837); built with
  that assignment, OpenEM gives 0.7201. With subpixel averaging on, the Tidy3D default, the two
  agree to 1e-4.
- **Fail closed.** Unsupported physics raises `NotImplementedError`. There is no silent degradation,
  because a silent fallback makes every later discrepancy impossible to attribute.
- **One known source of non-determinism.** The adjoint source of an objective is a
  `CustomCurrentSource` that expands into up to several thousand point dipoles; the batched injection
  kernel accumulates with `atomicAdd`, and float addition is not associative, so the arrival order
  changes the last bits. Gradients can only be compared to a tolerance (measured 4e-7 to 3.7e-6
  relative over five runs of a flux objective). All forward data are bitwise reproducible.
- **In a simulation description, a loss tangent holds at the middle of the band, unless the
  description says `"loss": "wideband"`.** By default the loss of a dielectric is simulated as
  the conductivity that gives the loss tangent there; at another frequency the material acts
  as a loss tangent of the given value times (middle frequency ÷ frequency). The builder warns
  when a band is wider than a factor of two and names the loss tangent that acts at its two
  ends. With `"loss": "wideband"` the loss tangent holds from one end of the band to the other
  within 1 %: a line on FR4 is then within 5 % of the closed form from 1 to 10 GHz, where the
  conductivity makes it lose 5.4 times too much at 1 GHz, and a stripline in that board, whose
  wave is a plane wave with a known attenuation, is within 0.5 %. The permittivity of such a board
  falls slowly with the frequency, as it must (4.50 at 1 GHz, 4.36 at 10 GHz for 4.4 at the
  middle), and the board no longer conducts at zero frequency. The assistant of the chat
  interface does not choose the option by itself. A `td.Simulation` can carry a dispersive
  medium instead.
- **A real metal is a perfect conductor with a surface resistance.** A `LossyMetalMedium`, or a
  material of a simulation description with a conductivity of 10⁴ S/m or more, occupies the same
  cells as a perfect conductor, and each of its surfaces loses power with the surface resistance
  √(π f μ0 / σ) of the middle of the band (for a `LossyMetalMedium`, the real part of Tidy3D's
  surface impedance there, which knows the roughness and the thickness the medium may carry). The
  real one grows as the root of the frequency: over 8 to 12 GHz the model loses 12 % too much at
  the low end and 9 % too little at the high end. The reactance of the surface is left out, except in a
  simulation where a lossy surface cuts the cells (the conformal treatment). With
  `"loss": "wideband"` in a description the surfaces carry the surface impedance √(j ω μ0 / σ) over
  the band instead, resistance and reactance: a waveguide is then within 0.8 % from 8 to 12 GHz,
  and the quality factors of nine modes between two plates within 0.3 % from 1.1 to 9.9 GHz. That
  is the impedance of a smooth conductor several skin depths thick; a foil thinner than about three
  skin depths at the low end of the band loses more there, and the builder warns. A foil that thin
  with 4 Ω per square or more is a film that lets part of the field through: a sheet of 50 Ω per
  square passes 21 % of the field of a wave that meets it head on; the model keeps the two sides of
  the sheet apart, and the builder says so. At the rim of a sheet the current crowds closer to the
  edge than the grid resolves, and what stops it there is the thickness of the foil. A metal that
  carries one (`thickness` of the `LossyMetalMedium`, or of the material in a description) loses at
  the rims of its sheets as a foil with a square end does: the conductors of a 50 Ω microstrip line
  then come out 2 to 4 % too high, and 5 to 6 % for 70 µm of foil or a strip under a millimetre
  wide, because the foil is taken as thin against the strip. Two rims that face each other across
  a gap are taken one by one, which is as good with two cells or more across the gap (two coupled
  lines 0.4 mm apart: within 4 %). With a gap of 0.2 mm, less than six times the foil, the
  strips lose up to 4.7 % too little in the odd mode, and the walls of the foil on the gap, which
  a sheet has not, give that mode 5 to 6 % less impedance in air than the simulation has. With a
  single cell across the gap neither rim gets its loss and the odd mode loses 40 % too little; the
  mesh gives such a gap two cells or more by itself. In a coplanar line over a ground plane the
  same walls draw the return current from the ground plane to the sheets beside the strip: with
  gaps of 0.1 to 0.4 mm the sheets of the simulation lose up to 11 % too little and its ground
  plane 10 to 31 % too much, 3.7 % too little at most in the sum, and the line has 3 to 13 % more
  impedance in air than the foil. In a stripline the strip of the simulation has up to 6.9 % more
  resistance than a strip 35 µm thick, and the line 4.8 % more impedance: the two nearly cancel
  in the attenuation (within 0.9 %), and the impedance stays too high. Without a thickness the
  strip of the microstrip
  line loses 30 to 43 % too little and the conductors of the whole line 20 to 29 %; the builder
  warns. A foil drawn with its thickness, as a box one or two cells thick, does no better (34 to 45
  % too little in the strip), has 2 to 8 % less impedance than the sheet and a time step two to six
  times shorter; the builder says to draw a sheet with a `thickness`. More cells through the thickness
  help only slowly, because nothing stands for the current that crowds at the outer edges of a body: in the
  mode solver a strip between two planes, 5 to 10 times as wide as it is thick, loses 24 to 26 % too little
  with one cell through it, 16 % with four and 12 to 13 % with eight, and a square bar in a square shield 19 %
  with four cells and 16 % with eight, on the average of four places on the grid, with the conformal
  treatment as well. With `"corners": true` the strips are within 1 % with four cells or more, and 9 % too
  high at worst with one; a square bar turned by 20 or 45 degrees is 1 to 5 % too low on the average with
  four and eight cells and 15 % at worst, where its tip passes between two nodes. It needs cells beside the
  strip that are no wider than the strip is thick: on a microstrip line with 35 µm of foil, 0.8 mm wide, the
  strip then loses 3 to 6 % too little, with cells twice as wide as the foil is thick 10 %, and on a 2.4 mm
  strip with cells six times as wide 20 to 26 %: there a sheet with a `thickness` is better (within 2 %).
  The loss of a coplanar line of thick copper, on seven meshes whose cells differ by up to three times, is
  0.4 to 4.6 % too low, and that of two strips side by side 0.7 to 2.6 %.
  The points where three edges meet keep the cells as they are: the resonance of a cavity with a square post
  that ends inside it is 0.5 % low with eight cells across the post, instead of 1.0 %. Conductors without
  outer edges, such as round rods and the walls of waveguides and cavities, do not
  have this error. A rim that crosses the grid in steps keeps the loss of its faces alone. Without the
  conformal treatment a wall that does not follow the grid is drawn in steps, and only the side of a
  cylinder along a grid axis is corrected for them: the stepped part of a sphere, a cone or a slanted side
  of a polygon loses between 17 % too little and 27 % too much, depending on the direction of the current. A
  flat wall between two grid lines is drawn on the nearer one, and a round wall can act up to 0.3 cell
  farther out than it is drawn: the TE111 mode of a round cavity comes out 1.3 % low with 30 cells across
  it. A wall named `pec` in the boundaries has no loss, and neither has a metal sheet that lies on the upper
  of the two walls across it, where the wall holds the field; the builder warns. A plane that is to lose
  power lies on the lower wall, or a cell or more inside the domain.
- **Cells that grow cost accuracy.** By default a cell may be 1.4 times as large as the one before it (`grading`
  in the `mesh` of a description). That alone puts the impedance of a line 0.4 to 0.8 % low, and a finer
  mesh removes only part of it: 0.35 and 0.5 % are left with cells two and four times as fine. With 1.2 it is
  0.1 to 0.3 %, for 10 to 60 % more cells.
- **Twelve layers send a little back at normal incidence as well.** A wave that meets them head on comes back with
  up to 3.4 × 10⁻⁴ of its amplitude (-69 dB), from `em.PML(num_layers=30)` with up to 1.3 × 10⁻⁵ (-98 dB); with
  only 8 layers the mode of a silicon guide came back with 6.9 × 10⁻⁴. Against 40 layers the gradients of such a
  guide are off by up to 0.1 % with 12 layers and by up to 1 % with 8.
- **A resonance without loss can grow slowly behind a perfectly matched layer.** A field that no absorber
  reaches keeps ringing, and it can gain from the layers. In a waveguide it is a TM wave
  just below its cut-off that does so, held by a piece of dielectric or a wider place close to the layers: they
  end on metal, and together they act on such a wave as a negative resistance. The exact solution for a guide
  with such layers grows at the rate of the solver, up to 1.3 % per period with 12 layers and 0.3 % with 30, and
  faster the closer the wave is held to the layers, so neither a shorter time step nor double precision changes
  it. A little real loss in the layers stops it, up to 34 cells to a wavelength:
  `em.PML(num_layers=30, loss=0.0007)`, which is also what "absorber" means in a description. They send back
  more than layers without loss: -85 dB at 45 degrees with 17 cells to a wavelength and -68 dB with 34, where 12
  layers without loss send back -95 dB. In 12 layers it takes `loss=0.017`, and then it is -44 and -36 dB.
  `Absorber` stops the growth as well, but on such fine grids it sends back much of what does not meet it head
  on, as in a guide near its cut-off. A film or a grating in a wide period does the same, with a wave that it
  guides just beyond the cut-off of the period, when the layers are within about a wavelength of it. Take a film
  of permittivity 1.28, 0.3 um thick, in a period of 1.2 um and 0.78 um from 12 layers: the energy of its wave at
  1.22 um grows by 2 % per period, which is 7 × 10⁻⁵ per step in cells of 4 nm. Both solvers and the eigenvalues
  of one step in double precision agree on that within 0.2 %. Such a wave holds little of the pulse, so it takes
  some 100,000 steps to show. 30 layers slow it down four to five times, 60 layers a hundred times and 3 um of
  air fifty times. An alpha in the layers does not help much: at best it was three times slower. A little loss as
  above stops it.
  A run that ends soon after its pulse hardly sees the growth; where the energy does rise again, the run says so.
- **A wave that carries its energy against its phase grows in a perfectly matched layer.** That follows from
  the stretched coordinates and not from the grid (E. Becache, S. Fauqueux and P. Joly, J. Comput. Phys. 188,
  399, 2003), so no number of cells helps. `StablePML`, whose layers are weaker, holds some of it: behind films
  of gold of 50 to 200 nm in cells of 50 nm and of 10 nm in cells of 5 nm, and behind the first crystal below,
  it was quiet for 40,000 steps; behind films of 10, 30 and 50 nm in cells of 2.5, 5 and 10 nm it was not. It
  pays at grazing angles, with up to 1.6e-4 of the amplitude back at 60 degrees from the normal and 4.7e-2 at
  80. Two things have such waves: a film of metal, a few nanometres or one or two cells thick, above a certain
  frequency, and a crystal whose three permittivities differ much. A slab with 12, 3 and 6 along the axes blew
  up after 9,000 steps and one with 6, 4 and 5 within a million; lithium niobate, nearly uniaxial, was quiet
  for a million. The run names the film or the crystal when its fields grow. Use `Absorber` on the sides where
  it leaves, or end it before the layers. In a description that side is `"slow_absorber"`; `"absorber"` is a PML
  with a little loss and does not help here. The builder says so when a film of metal thinner than 1.5 skin
  depths, or a crystal whose permittivities (`"permittivity": [2.19, 2.31, 2.31]`, along x, y and z) differ by
  more than a tenth, leaves through another kind of side, and a converted model gets that side by itself.
  A `"slow_absorber"` is two wavelengths of the background deep at the lowest frequency, and at least 40 cells.
  What an `Absorber` sends back depends on its depth in wavelengths, not on the number of its cells: of a wave
  that meets it at up to 30 degrees from the normal at most 10 % of the power for half a wavelength, 1.3 % for
  one and 0.004 % for two, and of one at 60 degrees 17 %, 9 % and 2 %. Where two wavelengths would more than
  double the grid, it is made as deep as that allows, and the notes of the description say so.
  A film of 12 nm between two layers that are only 220 nm apart grew by a factor of e in 690 steps, and in 190
  with 55 nm; with 820 nm it did not grow. Keep the layers a wavelength apart or more.
- **Leave three cells between the end of a body and an absorbing layer.** From the second grid line before a layer
  on, the grid has what stands on that line, so that a guide drawn up to the edge of the domain runs on through the
  layer. A film or a dielectric body that ends within those two cells is continued through the layer as well, and
  one that begins there is left out. The run names it and says how far to move the edge of the domain. Lumped
  elements, ports and perfect conductors stay as they are drawn. The lumped elements of a `td.Simulation` come
  from Tidy3D's client: with the averaging of `tidy3d-extras` it treats them like the bodies, and it leaves out
  one on the edge of the domain. OpenEM takes what it gives, and the run names them too.
- **A flux plane that runs through the side layers counts the power in them.** With `size=(em.inf, em.inf, 0)`
  and absorbing sides the plane reaches into the layers, where a field that is being absorbed still carries
  power. Tidy3D counts it too: for an archived grating antenna our flux agrees within 3e-4 with that power and
  would be 2.2 % off without it. How much it is depends on the layers and not on the structure, 15 % in one small
  domain. Give the plane the size of the domain where the power through the domain is meant.
- **The round and the slanted edges of a film are drawn in steps.** An edge along a grid axis gets the rule
  that lets the film act as wide as it is drawn; with 7 cells across a strip it is then within 0.042 of the
  exact share of power that passes, and without the rule up to 0.26 away (the table is in
  [`docs/chat.md`](chat.md)). Other edges do not have it, so a film of such an outline needs finer cells. A
  grid that comes from Tidy3D's client keeps the edges of films where that client puts them.
- **A film in a magnetic wall has its full strength, one in a plane of symmetry half of it on either side.** A
  resistive film or a lumped element that lies in a wall given as a boundary (`PMCBoundary`, `"pmc"`) acts as it
  does one cell further in. In a plane of `symmetry`, where the whole structure is given, the other half belongs
  to the image. So in half a model with a `"pmc"` wall in place of the symmetry, give a film in that plane half
  of its conductance, and an element twice its impedance.
- **An absorbing plane gives way to a guide that changes in front of it.** `ModeABCBoundary` and
  `InternalAbsorber`, and the wave ports that end in one, could give power to waves below their cut-off where
  the conductors are not the same all along the guide: a horn, a step, a round wall made of triangles. The
  field then grew, sooner or later. There the plane now leaves the E along the guide out of its one layer of
  cells, and follows a band with a response that has loss. It sends back -70 dB or less of the TE modes of
  hollow guides and -80 dB in a cable. Of 16 round guides with a wall that changes at random, none grew
  in 60,000 steps, at one frequency or over a band, where 7 and 6 grew before. For walls that cut the cells
  unevenly this rests on these runs, not on a proof. A mode with more than 1 % of its `|E|²` along the
  guide, such as a TM mode or that of a dielectric waveguide, needs this E: the plane stays as it was, and
  the run says what to do.
- **Without subpixel averaging, a narrow dispersive body that runs into an absorbing layer can grow without
  bound** after some ten thousand steps. It is stable with averaging, which is the default, and where the
  body ends before the layer.
- **The front of a strong wave in a nonlinear medium can become a jump.** The speed of the wave depends on
  its field there, so that the crests catch up with the troughs: with `P = eps0 chi2 E^2` and an index `n`
  after a way of `c n / (2 pi f chi2 E)`, if neither dispersion nor loss holds them back. From then on the
  equations have no smooth solution, and a run has spikes at the front that depend on the cells. The run
  says so when a front has become a few cells wide, as long as a wavelength has 25 cells or more.
- **Setting up a large grid takes long.** Turning the objects of a simulation into material
  arrays is done on the processor, once for a simulation: about a minute for 216 million cells
  (`benchmarks/README.md`), and longer than that where very many round shapes have to be averaged.
- **What rings without loss can grow over hundreds of thousands of time steps.** With absorbing layers on all
  six sides, four million steps were quiet with nothing but air, with a board of 4.4, with that board and its
  loss held over the band, and with a slab of gold: what is left after the pulse stayed at 1e-12 of its energy or
  less. A medium with a resonance without loss grew from two and a half million steps on, by 4 × 10⁻⁶ per step.
  Where periodic sides keep a wave in the domain that nothing absorbs, as the guided waves of a slab of silicon,
  the run diverged after 440,000 steps; with `em.PML(num_layers=30, loss=0.0007)` or `StablePML` it was quiet for
  a million. The runs of the validation set with absorbing layers take up to 767,000 steps; the longer ones, up
  to 3.6 million, are closed cavities, which do not grow.
- fp32 throughout.
- Code comments and docstrings are English; the pages under `docs/` are still Chinese.
