%%
%% FeynCAD.mp
%% Copyright (C) 1999-2004 Paolo Ribeca
%%
%% This file is part of FeynCAD package.
%% It is almost entirely based on file `feynmp.mp',
%% which derives from file `feynmf.dtx' from package `feynmf', which is
%% Copyright (C) 1989, 1990, 1992-1995 by Thorsten.Ohl@Physik.TH-Darmstadt.de
%% and placed under the GNU General Public License.
%% However, it should be noticed that the majority of the macros
%% contained in this file have been rewritten, and thus differ very much
%% from the corresponding original feynmp versions.
%%
%% FeynCAD is free software;
%% you can redistribute it and/or modify it under the terms
%% of the GNU General Public License as published by
%% the Free Software Foundation; either version 2, or (at your option)
%% any later version.
%%
%% This program is distributed in the hope that it will be useful,
%% but WITHOUT ANY WARRANTY; without even the implied warranty of
%% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
%% See the GNU General Public License for more details.
%%
%% You should have received a copy of the GNU General Public License
%% along with FeynCAD; see the file COPYING.
%% If not, write to the Free Software Foundation,
%% 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.
%% 
color foreground;
foreground = black;
vardef beginchar (expr c, wd, ht, dp) =
  beginfig(c);
    w:=wd;
    h:=ht;
enddef;
vardef endchar =
  setbounds currentpicture to (0,0)--(w,0)--(w,h)--(0,h)--cycle;
  endfig
enddef;
picture unitpixel;
unitpixel = nullpicture;
addto unitpixel contour unitsquare;
def t_ = \ enddef;
numeric thin,arrow_len,arrow_ang,dbl_arrow_multiplier,curly_len,dash_len,dot_len,
        wiggly_len,wiggly_slope,zigzag_len,zigzag_width;
thin := 1.5pt;
arrow_len := 2.5mm;
arrow_ang := 15;
dbl_arrow_multiplier := 160;
curly_len := 3mm;
dash_len := 3mm;
dot_len := 2.4mm;
wiggly_len := 4mm;
wiggly_slope := 60;
zigzag_len := 4mm;
zigzag_width := 2.4mm;
vardef getopt (suffix opt) (expr s) =
  save n, argp, escape, anchor, skip;
  numeric opt.first, opt.last, n, anchor;
  string opt[], opt[]arg;
  boolean opt[]tainted, argp, escape, skip;
  opt.first := 0;
  opt.last := 0;
  opt[opt.last] := "";
  argp := false;
  escape := false;
  anchor := 0;
  skip := true;
  for n = 1 upto length (s):
    if skip and (substring (n-1, n) of s = " "):
      anchor := anchor + 1;
    else:
      skip := false;
      if not escape and (substring (n-1, n) of s = ","):
        if substring (n, n+1) of s = ",":
          escape := true;
          opt[opt.last]tainted := true;
        else:
          if argp:
            opt[opt.last]arg := substring (anchor, n-1) of s;
          else:
            opt[opt.last] := substring (anchor, n-1) of s;
          fi
          anchor := n;
          argp := false;
          skip := true;
          opt.last := opt.last + 1;
        fi
      elseif not argp and (substring (n-1, n) of s = "="):
        opt[opt.last] := substring (anchor, n-1) of s;
        anchor := n;
        argp := true;
        skip := true;
      elseif argp or (substring (n-1, n) of s <> " "):
        escape := false;
      fi
    fi
  endfor
  if argp:
    opt[opt.last]arg := substring (anchor, length s) of s;
  else:
    opt[opt.last] := substring (anchor, length s) of s;
  fi
  for n = opt.first upto opt.last:
    if known opt[n]tainted:
      if opt[n]tainted:
        opt[n]arg := untaint_string opt[n]arg;
      fi
    fi
  endfor
enddef;
vardef untaint_string suffix s =
  save n, anchor;
  numeric n, anchor;
  anchor := 0;
  for n = 1 upto length (s) - 1:
    if substring (n-1,n+1) of s = ",,":
      substring (anchor, n-1) of s &
      hide (anchor := n)
    fi
  endfor
  substring (anchor, length s) of s
enddef;
vardef split_string (suffix comp) (expr s) =
  save n, anchor;
  numeric comp.first, comp.last, n, anchor;
  string comp[];
  comp.first := 0;
  comp.last := 0;
  comp[comp.last] := "";
  anchor := 0;
  for n = 1 upto length (s):
    if substring (n-1,n) of s = ".":
      comp[comp.last] := substring (anchor, n-1) of s;
      comp.last := comp.last + 1;
      anchor := n;
    fi
  endfor
  comp[comp.last] := substring (anchor, length s) of s;
enddef;
vardef match_prefix (expr prefix, s) =
  (prefix = substring (0, length prefix) of s)
enddef;
vardef match_numbered_prefix (expr prefix, s) =
  if (match_prefix(prefix,s)):
    to_number(substring(length prefix,length s) of s)
  else:
    0
  fi
enddef;
vardef match_prefix_and_pair (expr prefix, s) =
  if (match_prefix(prefix,s)):
    save total,first,second,ind;
    string total,first,second;
    numeric ind;
    total:=substring(length prefix,length s) of s;
    for n=1 upto length total:
      ind:=n;
      exitif substring (n-1,n) of total = ":";
    endfor
    if ind = (length total):
      (0,0)
    else:
      first:=substring(0,ind-1) of total;
      second:=substring(ind,length total) of total;
%      show first,second;
      (to_number(first),to_number(second))
    fi
  else:
    (0,0)
  fi
enddef;
vardef to_number (expr s) =
  save res,mult,char,ok;
  numeric res,mult;
  string char;
  boolean ok;
  res:=0;
  mult:=1;
  if length s > 3:
    0
  else:
    for n = 1 upto (length s-1):
      mult:=mult*10;
    endfor
    ok:=true;
    for n = 1 upto length s:
      if ok:
        char:=substring(n-1,n) of s;
        if isdigit char:
          res:=res+mult*hex char;
          mult:=mult/10;
        else:
          ok:=false;
        fi
      fi
    endfor
    if ok:
      res
    else:
      0
    fi
  fi
enddef;
vardef match_option (expr s, option) =
  save sc, optionc, n, i;
  numeric sc.first, sc.last, optionc.first, optionc.last;
  string sc[], optionc[];
  numeric n, i;
  split_string (sc, s);
  split_string (optionc, option);
  n := sc.last - sc.first;
  if n <> (optionc.last - optionc.first):
    false
  else:
    true
    for i = 0 upto n:
      and match_prefix (sc[sc.first+i],
                        optionc[optionc.first+i])
    endfor
  fi
enddef;
def save_picture text t =
  save t; picture t; forsuffixes p=t: p:=nullpicture; endfor
enddef;
def begin_sketch =
  begingroup save_picture currentpicture;
  sketchlevel := sketchlevel+1;
enddef;
def end_sketch =
  sketchlevel := sketchlevel-1;
  sketchpad[sketchlevel] := currentpicture;
  endgroup
enddef;
picture sketchpad[];
sketchlevel := 1;
vardef use_sketch text t =
  addto currentpicture also (sketchpad[sketchlevel] t)
enddef;
vardef cdraw expr p =
  draw p withcolor foreground
enddef;
vardef cfill expr p =
  fill p withcolor foreground
enddef;
vardef cfilldraw expr p =
  filldraw p withcolor foreground
enddef;
vardef cdrawdot expr p =
  drawdot p withcolor foreground
enddef;
vardef isdigit expr s =
  save n;
  (s = "0")
  for n = 1 upto 9:
    or (s = decimal n)
  endfor
enddef;
vardef digits_index (expr s, start) =
  save n, m, from, to;
  for n = start upto (length s)-1:
    if isdigit (substring (n,n+1) of s):
      from := n;
      for m = n upto length s:
        if not isdigit (substring (m,m+1) of s):
          to := m;
        fi
        exitif known to;
      endfor
    fi
    exitif known from;
  endfor
  (from, if known to: to else: infinity fi)
enddef;
vardef digits_to_brackets suffix suf =
  save s, idx;
  string s;
  pair idx;
  s = str suf;
  idx = (0,0);
  forever:
    idx := digits_index (s, xpart idx);
    exitif unknown xpart idx;
    s := substring (0,xpart idx) of s
      & "[]" & substring (ypart idx,infinity) of s;
  endfor
  s
enddef;
tile_grain := 1in/300;
vardef def_tile (suffix t) (expr wd, ht) =
  if not picture tlist.t:
    picture tlist.scantokens (digits_to_brackets t);
  fi
  tlist.t := nullpicture;
  tlist.t.dx := max (floor wd, 1);
  tlist.t.dy := max (floor ht, 1);
enddef;
vardef use_tile (suffix t) (expr x, y, wd, ht) =
  fill unitsquare xscaled wd yscaled ht shifted (x,y)
    withcolor background;
  if str t = "shaded":
    shade_rectangle (tile_grain, x, y, wd, ht);
  elseif str t = "hatched":
    shade_rectangle (tile_grain, x, y, wd, ht);
    shade_rectangle (-tile_grain, x, y, wd, ht);
  else:
    if (picture tlist.t):
      save numx,numy,effwd,effht;
      numeric numx,numy,effwd,effht;
      numx:=wd div tlist.t.dx;
      numy:=ht div tlist.t.dy;
      if (numx>0) and (numy>0):
        effwd:=numx*tlist.t.dx;
        effht:=numy*tlist.t.dy;
        fill unitsquare xscaled effwd yscaled effht shifted (x,y)
          withcolor background;
        for nx = 0 upto numx:
          for ny = 0 upto numy:
            addto currentpicture
              also (tlist.t shifted
                    ((x,y) + (nx*tlist.t.dx, ny*tlist.t.dy)) t_)
                withcolor foreground;
          endfor
        endfor
      fi
    else:
      errhelp "FeynCAD: your tiling has not been defined, "
            & "check spelling and reprocess!";
      errmessage "FeynCAD: tiling `" & str t & "' not known, "
               & "replaced by `shaded'";
      use_tile (shaded, x, y, wd, ht);
    fi
  fi
enddef;
vardef shade_rectangle (expr pensize, x, y, wd, ht) =
  save centralnum,dist,u,currentpen;
  pen currentpen;
  pickup pencircle scaled (2/3*pensize);
  centralnum := floor(abs((wd-ht)/2/pensize));
  if centralnum > 0:
    dist := abs(wd-ht)/centralnum;
  else:
    dist := 2*pensize;
  fi
  if wd > ht:
    if pensize > 0:
      for u = 0 upto centralnum:
        cdraw (x+u*dist,y)--(x+ht+u*dist,y+ht);
      endfor
      for u = 1 upto floor(ht/2/pensize):
        cdraw (x+wd-ht+u*dist,y)--(x+wd,y+ht-u*dist);
        cdraw (x,y+u*dist)--(x+ht-u*dist,y+ht);
      endfor
    else:
      for u = 0 upto centralnum:
        cdraw (x+u*dist,y+ht)--(x+ht+u*dist,y);
      endfor
      for u = 1 upto floor(ht/2/-pensize):
        cdraw (x+wd-ht+u*dist,y+ht)--(x+wd,y+u*dist);
        cdraw (x,y+ht-u*dist)--(x+ht-u*dist,y);
      endfor
    fi
  else:
    if pensize > 0:
      for u = 0 upto centralnum:
        cdraw (x,y+u*dist)--(x+wd,y+wd+u*dist);
      endfor
      for u = 1 upto floor(wd/2/pensize):
        cdraw (x+u*dist,y)--(x+wd,y+wd-u*dist);
        cdraw (x,y+ht-wd+u*dist)--(x+wd-u*dist,y+ht);
      endfor
    else:
      for u = 0 upto centralnum:
        cdraw (x,y+wd+u*dist)--(x+wd,y+u*dist);
      endfor
      for u = 1 upto floor(wd/2/-pensize):
        cdraw (x+wd-u*dist,y)--(x,y+wd-u*dist);
        cdraw (x+wd,y+ht-wd+u*dist)--(x+u*dist,y+ht);
      endfor
    fi
  fi
enddef;
def addto_tile (suffix t) =
  addto tlist.t
enddef;
vardef tile_from_string (suffix t) (expr str) =
  tile_grain := max (floor tile_grain, 1);
  save grain, mx, x, y, n, c, pic;
  string c;
  picture pic;
  pic := nullpicture;
  grain := tile_grain;
  mx := 0;
  x := 0;
  y := 0;
  for n := 1 upto length str:
    c := substring (n-1,n) of str;
    if c = "/":
      mx := max (mx, x);
      y := y+1;
      x := 0;
    elseif c = "*":
      addto pic also (unitpixel shifted (x,-y) t_);
      x := x+1;
    elseif c = ".":
      x := x+1;
    fi
  endfor
  def_tile (t, grain*mx, grain*(y+1));
  addto_tile (t) also (pic shifted (0,y) scaled grain t_);
  pic := nullpicture;
enddef;
tile_from_string (gray10,
  "  ...  /"&
  "  .*.  /"&
  "  ...  ");
tile_from_string (gray25,
  "  ..  /"&
  "  *.  ");
tile_from_string (gray50,
  "  .*  /"&
  "  *.  ");
tile_from_string (gray75,
  "  **  /"&
  "  .*  ");
tile_from_string (gray90,
  "  ***  /"&
  "  *.*  /"&
  "  ***  ");
vardef make_halftone (suffix t) (expr g, wd, ht) =
  def_tile (t, wd, ht);
  addto tlist.t contour unitsquare
    xscaled wd yscaled ht withcolor ((1-g)*foreground + g*background)
enddef;
vardef tile (suffix t) (expr p) =
  save u, x, y, max_x, min_x, max_y, min_y, xx, yy;
  -max_x = -max_y = min_x = min_y = infinity;
  for u = 0 step 0.1 until length p:
    x := xpart (point u of p);
    y := ypart (point u of p);
    max_x := max(max_x, x);
    max_y := max(max_y, y);
    min_x := min(min_x, x);
    min_y := min(min_y, y);
  endfor
  begin_sketch
    use_tile (t, min_x, min_y, max_x-min_x, max_y-min_y);
    clip currentpicture to p;
  end_sketch;
  use_sketch;
enddef;
vardef drawtile (suffix t) (expr p) =
  tile (t, p);
  cdraw p
enddef;
vardef use_halftone (expr g, x, y, wd, ht) =
  fill unitsquare xscaled wd yscaled ht
    shifted (x,y) withcolor ((1-g)*foreground + g*background)
enddef;
vardef halftone (expr g, p) =
  fill p withcolor ((1-g)*foreground + g*background)
enddef;
vardef drawhalftone (expr g, p) =
  fill p withcolor ((1-g)*foreground + g*background);
  cdraw p
enddef;
vardef shade expr p =
  tile (shaded, p)
enddef;
vardef hatch expr p =
  tile (hatched, p)
enddef;
vardef emptydraw expr p =
  unfill p;
  cdraw p;
enddef;
vardef shadedraw expr p =
  unfill p;
  shade p;
  cdraw p;
enddef;
vardef hatchdraw expr p =
  unfill p;
  hatch p;
  cdraw p;
enddef;
vardef parrow(expr p, frac, thk) =
  save efflen,pendim,tbefore,tafter,before,after,rcorner,lcorner,displ,shape,corr,currentpen;
  pair before,after,rcorner,lcorner;
  numeric efflen,pendim,tbefore,tafter,displ,corr;
  path shape;
  pendim:=max((xpart(top(0,0)-bot(0,0))++ypart(top(0,0)-bot(0,0))),
              (xpart(rt(0,0)-lft(0,0))++ypart(rt(0,0)-lft(0,0))));
%  show pendim;
  efflen:=max(arrow_len,4*pendim*thk);
  displ:=efflen*sind(arrow_ang);
  corr:=pendim*cosd(arrow_ang)/2/sind(arrow_ang);
  tbefore:=arctime (frac*arclength(p)-(efflen-corr)/2) of p;
  tafter:=arctime (frac*arclength(p)+(efflen+corr)/2) of p;
  before:=point tbefore of p;
  after:=point tafter of p;
  rcorner:=before shifted (displ*dir angle (direction tbefore of p rotated -90));
  lcorner:=before shifted (displ*dir angle (direction tbefore of p rotated 90));
  shape:=after {direction tafter of p rotated (180+arrow_ang)} ..
               {direction tbefore of p rotated (180+arrow_ang)}
         rcorner {direction tbefore of p rotated (90-arrow_ang)} ..
                 {direction tbefore of p rotated (90+arrow_ang)}
         lcorner {direction tbefore of p rotated (-arrow_ang)} ..
                 {direction tafter of p rotated (-arrow_ang)} cycle;
  pen currentpen;
  pickup pencircle scaled (efflen/15);
  cfill shape;
  cdraw shape;
enddef;
vardef wiggly expr p =
  save wpp,denom;
  numeric wpp,denom;
  wpp := ceiling (arclength(p) / wiggly_len);
  denom := wpp/arclength(p);
  for k=0 upto wpp-1:
   point arctime k/denom of p of p
        {direction arctime k/denom of p of p rotated wiggly_slope} ..
   point arctime (k+.5)/denom of p of p
        {direction arctime (k+.5)/denom of p of p rotated -wiggly_slope} ..
  endfor
  if cycle p: cycle else: point infinity of p fi
enddef;
vardef curly expr p =
  save cpp,denom,internal_fraction,internal_tension;
  numeric cpp,denom,internal_fraction,internal_tension;
  cpp := ceiling (arclength(p) / curly_len);
  internal_fraction := 1/3; %2/5;
  internal_tension := 1.5;
  if cycle p:
    denom := cpp/arclength(p);
    for k=0 upto cpp-1:
      point arctime (k-1/2)/denom of p of p shifted
          (curly_len/internal_tension*
           dir angle (direction arctime (k-1/2)/denom of p of p rotated -90)) ..
      point arctime (k+1/3)/denom of p of p
          {direction arctime (k+1/3)/denom of p of p rotated 90} ..
      point arctime (k-1/3)/denom of p of p
          {direction arctime (k-1/3)/denom of p of p rotated -90} ..
    endfor
    cycle
  else:
    denom := (cpp+2)/arclength(p);
    point 0 of p
          {direction 0 of p} .. tension 4 ..
    point arctime 1/denom of p of p
          {direction arctime 1/denom of p of p rotated -60} ..
    for k=2 upto cpp:
      point arctime (k-1/2)/denom of p of p shifted
          (curly_len/internal_tension*
           dir angle (direction arctime (k-1/2)/denom of p of p rotated -90)) ..
      point arctime (k+internal_fraction)/denom of p of p
          {direction arctime (k+internal_fraction)/denom of p of p rotated 90} ..
      point arctime (k-internal_fraction)/denom of p of p
          {direction arctime (k-internal_fraction)/denom of p of p rotated -90} ..
    endfor
      point arctime (cpp+1/2)/denom of p of p shifted
          (curly_len/internal_tension*
           dir angle (direction arctime (cpp+1/2)/denom of p of p rotated -90)) ..
      point arctime (cpp+1)/denom of p of p
          {direction arctime (cpp+1)/denom of p of p rotated 60} .. tension 4 ..
          {direction infinity of p}
      point infinity of p
  fi
enddef;
vardef zigzag expr p =
  save zpp,denom,internal_fraction,one_minus_internal_fraction;
  numeric zpp,denom,internal_fraction,one_minus_internal_fraction;
  zpp := ceiling (arclength(p) / (zigzag_len/2));
  denom := zpp/arclength(p);
  internal_fraction := 1/3;
  one_minus_internal_fraction := 1-internal_fraction;
  if cycle p:
    denom := zpp/arclength(p);
    for k=0 upto zpp-1:
      point arctime (k+internal_fraction)/denom of p of p shifted
        (zigzag_width/2
         * dir angle (direction arctime (k+internal_fraction)/denom of p of p rotated 90)) --
      point arctime (k+one_minus_internal_fraction)/denom of p of p shifted
        (zigzag_width/2
         * dir angle (direction arctime (k+one_minus_internal_fraction)/denom of p of p rotated -90)) --
    endfor
    cycle
  else:
    denom := (zpp+2)/arclength(p);
    point 0 of p --
    point arctime 1/denom of p of p --
    for k=1 upto zpp:
      point arctime (k+internal_fraction)/denom of p of p shifted
        (zigzag_width/2
         * dir angle (direction arctime (k+internal_fraction)/denom of p of p rotated 90)) --
      point arctime (k+one_minus_internal_fraction)/denom of p of p shifted
        (zigzag_width/2
         * dir angle (direction arctime (k+one_minus_internal_fraction)/denom of p of p rotated -90)) --
    endfor
    point arctime (zpp+1)/denom of p of p --
    point infinity of p
  fi
enddef;
save vsty_hash;
def style_def suffix s =
  vsty_hash.s := 1;
  expandafter quote vardef scantokens ("draw_" & str s)
enddef;
vardef vsty_exists suffix s =
  known vsty_hash.s
enddef;
vardef valid_style expr s =
  expandafter vsty_exists scantokens (s)
enddef;
style_def phantom expr p =
  \
enddef;
style_def phantom_arrow expr p =
  parrow(p,0.5,1);
enddef;
style_def plain expr p =
  cdraw p;
enddef;
style_def plain_arrow expr p =
  cdraw p;
  parrow(p,0.5,1);
enddef;
style_def dbl_plain expr p =
  draw_double p;
enddef;
style_def dbl_plain_arrow expr p =
  draw_double_arrow p;
enddef;
style_def wiggly expr p =
  cdraw (wiggly p);
enddef;
style_def dbl_wiggly expr p =
  draw_double (wiggly p);
enddef;
style_def curly expr p =
  cdraw (curly p);
enddef;
style_def dbl_curly expr p =
  draw_double (curly p);
enddef;
style_def zigzag expr p =
  cdraw (zigzag p);
enddef;
style_def dbl_zigzag expr p =
  draw_double (zigzag p);
enddef;
style_def dashes expr p =
  save dpp,denom;
  numeric dpp,denom;
  dpp := ceiling (arclength(p) / dash_len);
  denom := dpp/arclength(p);
  for k=0 upto dpp-1:
   cdraw point arctime (k+.2)/denom of p of p 
      {direction arctime (k+.2)/denom of p of p} ..
      {direction arctime (k+.8)/denom of p of p}
    point arctime (k+.8)/denom of p of p;
  endfor
enddef;
style_def dbl_dashes expr p =
  save dpp,denom;
  numeric dpp,denom;
  dpp := ceiling (arclength(p) / dash_len);
  denom := dpp/arclength(p);
  for k=0 upto dpp-1:
   cdraw point arctime (k+.2)/denom of p of p shifted 
     (5/6*thin*dir angle (direction arctime (k+.2)/denom of p of p rotated 90))
      {direction arctime (k+.2)/denom of p of p} ..
      {direction arctime (k+.8)/denom of p of p}
    point arctime (k+.8)/denom of p of p shifted
     (5/6*thin*dir angle (direction arctime (k+.8)/denom of p of p rotated 90));
   cdraw point arctime (k+.2)/denom of p of p shifted
     (5/6*thin*dir angle (direction arctime (k+.2)/denom of p of p rotated -90))
      {direction arctime (k+.2)/denom of p of p} ..
      {direction arctime (k+.8)/denom of p of p}
    point arctime (k+.8)/denom of p of p shifted
     (5/6*thin*dir angle (direction arctime (k+.8)/denom of p of p rotated -90));
  endfor
enddef;
style_def beam expr p =
  save dpp,denom;
  numeric dpp,denom;
  dpp := ceiling (arclength(p) / dash_len);
  denom := (dpp+3/5)/arclength(p);
  for k=0 upto dpp-1:
   draw_double point arctime (k+3/5)/denom of p of p
      {direction arctime (k+3/5)/denom of p of p} ..
      {direction arctime (k+1)/denom of p of p}
    point arctime (k+1)/denom of p of p;
  endfor
enddef;
style_def beam_arrow expr p =
  draw_beam p;
  parrow(p,0.5,dbl_arrow_multiplier/100);
enddef;
style_def dbl_dashes_arrow expr p =
  draw_dbl_dashes p;
  parrow(p,0.5,dbl_arrow_multiplier/100);
enddef;
style_def dashes_arrow expr p =
  draw_dashes p;
  parrow(p,0.5,1);
enddef;
style_def dots expr p =
  save dpp,denom;
  numeric dpp,denom;
  dpp := ceiling (arclength(p) / dot_len);
  denom := (dpp+2)/arclength(p);
  for k=0 upto dpp:
    cdrawdot point arctime (k+1)/denom of p of p;
  endfor
enddef;
style_def dbl_dots expr p =
  save dpp,denom,oldpen;
  numeric dpp,denom;
  pen oldpen;
  oldpen := currentpen;
  dpp := ceiling (arclength(p) / dot_len);
  denom := (dpp+2)/arclength(p);
  pickup oldpen scaled 8/3;
  for k=0 upto dpp:
    cdrawdot point arctime (k+1)/denom of p of p;
  endfor
  pickup oldpen scaled 2/3;
  for k=0 upto dpp:
    undrawdot point arctime (k+1)/denom of p of p;
  endfor
  pickup oldpen;
enddef;
style_def dbl_dots_arrow expr p =
  draw_dbl_dots p;
  parrow(p,0.5,dbl_arrow_multiplier/100);
enddef;
style_def dots_arrow expr p =
  draw_dots p;
  parrow(p,0.5,1);
enddef;
style_def double expr p =
  save oldpen;
  pen oldpen;
  oldpen := currentpen;
  pickup oldpen scaled 8/3;
  cdraw p;
  pickup oldpen scaled 2/3;
  undraw p;
  pickup oldpen;
enddef;
style_def double_arrow expr p =
  draw_double p;
  parrow(p,0.5,dbl_arrow_multiplier/100);
enddef;
style_def vanilla expr p = draw_plain p enddef;
style_def fermion expr p = draw_plain_arrow p enddef;
style_def quark expr p = draw_plain_arrow p enddef;
style_def electron expr p = draw_plain_arrow p enddef;
style_def photon expr p = draw_wiggly p enddef;
style_def boson expr p = draw_wiggly p enddef;
style_def gluon expr p = draw_curly p enddef;
style_def heavy expr p = draw_dbl_plain_arrow p enddef;
style_def ghost expr p = draw_dots_arrow p enddef;
style_def scalar expr p = draw_dashes_arrow p enddef;
vardef fermion expr path_arg =
  parrow(path_arg,0.5,1);
  path_arg
enddef;
vardef photon expr path_arg =
  wiggly path_arg
enddef;
vardef gluon expr path_arg =
  curly path_arg
enddef;
vardef handle_line_style (suffix sty) (expr name) =
  if valid_style name:
    sty := name;
  else:
    errhelp "FeynCAD: your linestyle is not recognizable, "
          & "check spelling and reprocess!";
    errmessage "FeynCAD: line style `" & name & "' not known, "
             & "replaced by `vanilla'";
    sty := "vanilla";
  fi
enddef;
vardef get_argument (expr opt, arg) (suffix variable) =
  if known arg:
    variable := arg;
  else:
    message "FeynCAD: option `" & opt & "' needs an argument.  Ignored.";
  fi
enddef;
vardef ignore_option (expr opt, arg)=
  if known arg:
    message "FeynCAD: ignoring option " & opt & "=" & arg & ".";
  else:
    message "FeynCAD: ignoring option " & opt & ".";
  fi
enddef;
vardef canonicalize_filling suffix f =
  if known f:
    if is_a_number (f):
      if scantokens f <= 1:
        f :=
        if scantokens f = 1:
          "full"
        elseif scantokens f > 0:
          "shaded"
        elseif scantokens f = 0:
          "empty"
        else:
          "hatched"
        fi;
      fi
    fi
  fi
enddef;
vardef handle_vertex_option (suffix v) (expr opt, arg) =
  if match_option (opt, "decoration.shape"):
    if known arg:
      make_decor_shape (v.decor.shape, arg);
    else:
      message "FeynCAD: option `decor.shape' needs an argument.  Ignored.";
    fi
  elseif match_option (opt, "decoration.filled"):
    get_argument (opt, arg, v.decor.sty);
    canonicalize_filling v.decor.sty;
  elseif match_option (opt, "decoration.size"):
    get_argument (opt, scantokens (arg), v.decor.size);
  elseif match_option (opt, "decoration.border"):
    get_argument (opt, scantokens (arg), v.decor.border);
  elseif match_option (opt, "decoration.angle"):
    get_argument (opt, scantokens (arg), v.decor.ang);
  elseif match_option (opt, "foreground"):
    get_argument (opt, scantokens (arg), v.fore);
  elseif match_option (opt, "background"):
    get_argument (opt, scantokens (arg), v.back);
  else:
    ignore_option (opt, arg);
  fi
enddef;
vardef make_decor_shape (suffix p) (expr n) =
  if match_prefix (n, "circle"): p := fullcircle;
  elseif match_prefix (n, "square"):
    p := unitsquare shifted -(.5,.5);
  elseif match_prefix (n, "cross"): p := polycross 4;
  elseif match_prefix (n, "triangle"): p := polygon 3;
  elseif match_prefix (n, "triagon"): p := polygon 3;
  elseif match_prefix (n, "diamond"): p := polygon 4;
  elseif match_prefix (n, "tetragon"): p := polygon 4;
  elseif match_prefix (n, "pentagon"): p := polygon 5;
  elseif match_prefix (n, "hexagon"): p := polygon 6;
  elseif match_prefix (n, "triagram"): p := polygram 3;
  elseif match_prefix (n, "tetragram"): p := polygram 4;
  elseif match_prefix (n, "pentagram"): p := polygram 5;
  elseif match_prefix (n, "hexagram"): p := polygram 6;
  elseif match_prefix (n, "triacross"): p := polycross 3;
  elseif match_prefix (n, "tetracross"): p := polycross 4;
  elseif match_prefix (n, "pentacross"): p := polycross 5;
  elseif match_prefix (n, "hexacross"): p := polycross 6;
  else:
    save value_cross,value_gon,value_gram,value_star;
    numeric value_cross,value_gon,value_gram,value_star;
    value_cross := match_numbered_prefix ("polycross", n);
    value_gon := match_numbered_prefix ("polygon", n);
    value_gram := match_numbered_prefix ("polygram", n);
    value_star := match_numbered_prefix ("polystar", n);
    if value_cross <> 0: p := polycross value_cross;
    elseif value_gon <> 0: p := polygon value_gon;
    elseif value_gram <> 0: p := polygram value_gram;
    elseif value_star <> 0: p := polystar value_star;
    else:
      save parameters_rect,parameters_rrect,parameters_ell;
      pair parameters_rect,parameters_rrect,parameters_ell;
      parameters_rect := match_prefix_and_pair ("rectangle", n);
      parameters_rrect := match_prefix_and_pair ("rrectangle", n);
      parameters_ell := match_prefix_and_pair ("ellipse", n);
      if (xpart parameters_rect <> 0) and (ypart parameters_rect <> 0):
        p := rectangle(xpart parameters_rect,ypart parameters_rect);
      elseif (xpart parameters_rrect <> 0) and (ypart parameters_rrect <> 0):
        p := rrectangle(xpart parameters_rrect,ypart parameters_rrect);
      elseif (xpart parameters_ell <> 0) and (ypart parameters_ell <> 0):
        p := ellipse(xpart parameters_ell,ypart parameters_ell);
      else:
        message "FeynCAD: invalid argument `" & n
              & "' to option `decor.shape'.  Ignored.";
      fi
    fi
  fi
enddef;
vardef is_a_number expr s =
  save n;
  if known s:
    (true
     for n = 1 upto length s:
       and ((substring (n-1,n) of s = ".")
            or (substring (n-1,n) of s = "-")
            or isdigit substring (n-1,n) of s)
      endfor)
  else:
    false
  fi
enddef;
vardef FeynCADLine (expr linesty, p) =
  save nopt, sty, wd, rub;
  numeric nopt, wd, rub;
  save  fore, back;
  color fore, back;
  string sty;
  getopt (opt, linesty);
  sty := opt[opt.first];
  if known opt[opt.first]arg:
    message "FeynCAD: line styles don't take arguments.  "
             & "Argument `" & opt[opt.first]arg & "' ignored.";
  fi
  opt.first := opt.first + 1;
  for nopt = opt.first upto opt.last:
    if match_option (opt[nopt], "width"):
      get_argument (opt[nopt], scantokens (opt[nopt]arg), wd);
    elseif match_option (opt[nopt], "foreground"):
      get_argument (opt[nopt], scantokens (opt[nopt]arg), fore);
    elseif match_option (opt[nopt], "background"):
      get_argument (opt[nopt], scantokens (opt[nopt]arg), back);
    elseif match_option (opt[nopt], "rubout"):
      get_argument (opt[nopt], scantokens (opt[nopt]arg), rub);
    else:
      ignore_option (opt[nopt], opt[nopt]arg);
    fi
  endfor
  handle_line_style (sty, sty);
  begingroup
    if known fore:
      save foreground;
      color foreground;
      foreground = fore;
    fi
    if known back:
      save background;
      color background;
      foreground = back;
    fi
    vdraw_arc_rubout (rub, sty, wd, p);
  endgroup;
enddef;
vardef FeynCADVertex (expr vtxsty, pos) =
  save nopt, v;
  numeric nopt, v.decor.size, v.decor.border, v.decor.ang;
  pair v.loc;
  string v.lbl, v.decor.sty;
  path v.decor.shape;
  color v.fore, v.back;
  v.loc := pos;
  v.decor.size := decor_size;
  getopt (opt, vtxsty);
  for nopt = opt.first upto opt.last:
    handle_vertex_option (v, opt[nopt], opt[nopt]arg);
  endfor
  vdraw_vertex v;
enddef;
vardef vdraw_arc (expr sty, wd, arc) =
  if known wd:
    save currentpen;
    pen currentpen;
    pickup pencircle scaled wd;
  fi
  scantokens ("draw_" & sty) (arc);
enddef;
let plain_draw = draw;
vardef vdraw_arc_rubout (expr rub, sty, wd, arc) =
  if known rub:
    if rub <> 1:
      begingroup
        def draw expr p =
%          erase plain_draw (subpath (.1,.9)*length(p) of p)
          save foreground;
          color foreground;
          foreground := background;
          plain_draw p
        enddef;
        vdraw_arc (sty, rub*wd, arc);
        let draw = plain_draw;
      endgroup;
    fi
  fi
  vdraw_arc (sty, wd, arc);
enddef;
vardef vdraw_vertex suffix v =
  if known v.decor.shape:
    if known v.fore:
      save foreground;
      color foreground;
      foreground = v.fore;
    fi
    if known v.back:
      save background;
      color background;
      background = v.back;
    fi
    if known v.decor.border:
      save currentpen;
      pen currentpen;
      pickup pencircle scaled v.decor.border;
    fi
    if known v.decor.sty:
      if v.decor.sty = "empty":
        emptydraw (
      elseif v.decor.sty = "full":
        cfilldraw (
      elseif is_a_number v.decor.sty:
        drawhalftone (1 - scantokens v.decor.sty / 100,
      else:
        drawtile (scantokens v.decor.sty,
      fi
    else:
      cfilldraw (
    fi
        v.decor.shape
          if known v.decor.ang: rotated v.decor.ang fi
          scaled v.decor.size shifted v.loc);
  fi
enddef;
path nullpath;
nullpath := (0,0) .. cycle;
vardef polygon expr n =
  if (n > 2):
    if (n < 100):
      for i = 1 upto n:
        (.5up rotated (360/n*i)) --
      endfor
      cycle
    else:
      fullcircle
    fi
  else:
    nullpath
  fi
enddef;
vardef polygram expr n =
  if (n > 2):
    if (n < 100):
      for i = 1 upto n:
        (.5up rotated (360/n*i)) --
        (.2up rotated (360/n*(i+.5))) --
      endfor
      cycle
    else:
      fullcircle
    fi
  else:
    nullpath
  fi
enddef;
vardef polycross expr n =
  if (n > 1):
    if (n < 100):
      for i = 1 upto n:
        origin -- (.5up rotated (360/n*i)) --
      endfor
      cycle
    else:
      fullcircle
    fi
  else:
    nullpath
  fi
enddef;
vardef polystar expr n =
  if (n > 2):
    if (n < 100):
      for i = 1 upto n:
        (.5up rotated (360/n*i)) --
        (  ( (.5up rotated (360/n*i))--(.5up rotated (360/n*(i+2)) )  ) 
           intersectionpoint
           ( (.5up rotated (360/n*(i-1)))--(.5up rotated (360/n*(i+1))) )  ) --
      endfor
      cycle
    else:
      fullcircle
    fi
  else:
    nullpath
  fi
enddef;
vardef rectangle(expr x, y) =
  save scale,effx,effy;
  numeric scale,effx,effy;
  scale:=max(x,y);
  effx:=x/scale/2;
  effy:=y/scale/2;
  (-effx,-effy) -- (effx,-effy) -- (effx,effy) -- (-effx,effy) -- cycle
enddef;
vardef rrectangle(expr x, y) =
  save scale,effx,effy,frac,corner;
  numeric scale,effx,effy,frac,corner;
  scale:=max(x,y);
  effx:=x/scale/2;
  effy:=y/scale/2;
  frac:=2/3;
  corner:=min(effx,effy)*frac;
  (effx-corner,-effy){right} .. {up}(effx,-effy+corner) --
  (effx,effy-corner){up} .. {left}(effx-corner,effy) --
  (-effx+corner,effy){left} .. {down}(-effx,effy-corner) --
  (-effx,-effy+corner){down} .. {right}(-effx+corner,-effy) --
    cycle
enddef;
vardef ellipse(expr x, y) =
  save scale,effx,effy;
  numeric scale,effx,effy;
  scale:=max(x,y);
  effx:=x/scale;
  effy:=y/scale;
  fullcircle xscaled effx yscaled effy
enddef;
endinput;
\endinput
%%
%% End of file `FeynCAD.mp'.
