// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Mingdian Liu
//
// The numbers of the faces and domains of a COMSOL model, as COMSOL itself counts them, for
//
//     python -m openem.migrate model.java --numbers openem_numbers.txt -o model.json
//
// A "Model File for Java" names faces and domains by number only, and OpenEM finds them by a rule of its own. With this
// list it takes COMSOL's word instead. Open the model in COMSOL, build its geometry, and run these lines as a method:
// Developer > New Method, paste, and "Run Method". The file is written to the home folder; the security settings of
// COMSOL have to allow methods to write files. Only the component "comp1" with the geometry "geom1" is listed: change
// the two names where the model has others.
//
// Written from the documentation of COMSOL's programming interface (GeomMeasureFinal, GeomInfo); OpenEM's tests cannot
// run it. Each line: dimension (2 face, 3 domain), number, the box in x, y and z, and the area or the volume.
String component = "comp1", geometry = "geom1";
String path = System.getProperty("user.home") + "/openem_numbers.txt";
try {
  java.io.PrintWriter out = new java.io.PrintWriter(path, "UTF-8");
  int[] count = {0, 0, model.component(component).geom(geometry).getNBoundaries(),
    model.component(component).geom(geometry).getNDomains()};
  for (int dimension = 2; dimension <= 3; dimension++) {
    for (int number = 1; number <= count[dimension]; number++) {
      model.component(component).measure().selection().geom(geometry, dimension);
      model.component(component).measure().selection().set(new int[]{number});
      double[] box = model.component(component).measure().getBoundingBox();
      double size = model.component(component).measure().getVolume();
      StringBuilder line = new StringBuilder(dimension + " " + number);
      for (double at : box) {
        line.append(" ").append(at);
      }
      out.println(line.append(" ").append(size));
    }
  }
  out.close();
} catch (java.io.IOException e) {
  throw new RuntimeException("the list could not be written to " + path + ": " + e.getMessage());
}
