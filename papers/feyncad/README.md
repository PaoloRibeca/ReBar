# papers/feyncad: the FeynCAD MetaPost macros

`FeynCAD.mp` holds the MetaPost macros of FeynCAD (Paolo Ribeca, 1999–2004), with which the Feynman graphs of the
papers are drawn. It derives from `feynmp.mp` of T. Ohl's feynmf package, and like it is released under the GNU
General Public License, version 2 or later (see the header of the file).

A figure calls `FeynCADLine("<style>,width=1thin,...", <path>)` and `FeynCADVertex("decoration.shape=<shape>,...",
<point>)` between `beginchar` and `endchar` (for example `../large-order/figures/diagrams.mp`), and is built with

    MPINPUTS=../../feyncad: mpost -tex=latex diagrams.mp

and `epstopdf` on the EPS files it writes, one per `beginchar`, which the papers' Makefiles do.
