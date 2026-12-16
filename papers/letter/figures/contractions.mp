% contractions.mp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
%
% Fig. 1 of the Letter: the three Wick contractions of <V_3^2>_0/2, drawn with the FeynCAD macros
% (../../feyncad/FeynCAD.mp) in the line and point styles of the large-order paper (../../large-order/figures/
% glyphs.mp, written by theories/drawgraph.py --styles): solid lines are the longitudinal propagator, dashed ones the
% transverse one, the grey loop the coincident propagator T = 3 Delta_L + (N-1) Delta_T, filled points carry Phi.
% The figure is written to contractions-1.eps; the Makefile of the Letter converts it:
% MPINPUTS=../../feyncad:../../large-order/figures: mpost -tex=latex contractions.mp
prologues := 3;
outputtemplate := "%j-%c.eps";
verbatimtex
%&latex
\documentclass{article}\usepackage{amsmath,amssymb}\begin{document}
etex
input FeynCAD;
input glyphs;
def Ln(expr p) = line_L(p) enddef;
def Lt(expr p) = line_T(p) enddef;
def Lg(expr p) = line_H(p) enddef;
def VF(expr z) = point_Phi(z) enddef;
% a grey loop at z, pointing in the direction a, of size t
def loopg(expr z, a, t) = Lg(z{dir (a - 50)}..z + ((t,0) rotated a){dir (90 + a)}..{dir (180 + a + 50)}z) enddef;
W := 88mm; H := 24mm; s := 13mm; yy := 6.5mm;
pair p, q;
beginchar(1, W, H, 0);
  % 1/2 I_tad
  % (the loops along the line and outwards, as the graph of D_H in Table tab:diagrams of the large-order paper)
  p := (6.5mm, yy); q := p + (s, 0);
  Ln(p--q); loopg(p, 180, 5.5mm); loopg(q, 0, 5.5mm); VF(p); VF(q);
  label.bot(btex $\vec x$ etex, p - (0, 1mm)); label.bot(btex $\vec y$ etex, q - (0, 1mm));
  label(btex $\tfrac12\,I_{\rm tad}$ etex, 0.5[p,q] + (0, 13mm));
  label(btex $+$ etex, q + (8.5mm, 0));
  % 3 I_LLL
  p := (36mm, yy); q := p + (s, 0);
  Ln(p{dir 65}..{dir -65}q); Ln(p--q); Ln(p{dir -65}..{dir 65}q); VF(p); VF(q);
  label.lft(btex $\vec x$ etex, p - (1mm, 0)); label.rt(btex $\vec y$ etex, q + (1mm, 0));
  label(btex $3\,I_{\rm LLL}$ etex, 0.5[p,q] + (0, 13mm));
  label(btex $+$ etex, q + (9mm, 0));
  % (N - 1) I_LTT
  p := (67mm, yy); q := p + (s, 0);
  Lt(p{dir 65}..{dir -65}q); Ln(p--q); Lt(p{dir -65}..{dir 65}q); VF(p); VF(q);
  label.lft(btex $\vec x$ etex, p - (1mm, 0)); label.rt(btex $\vec y$ etex, q + (1mm, 0));
  label(btex $(N-1)\,I_{\rm LTT}$ etex, 0.5[p,q] + (0, 13mm));
endchar;
end.
