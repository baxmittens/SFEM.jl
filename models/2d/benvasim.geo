//-----------------------------------------------------
// Punkte der äußeren Rechteck-Domäne
//-----------------------------------------------------
Mesh.SaveAll = 0; 
//Mesh.MshFileVersion = 2.2;
lc0 = 5;
lc1 = 0.25;
lc2 = 0.075;
Point(1) = {-25, -100, 0, lc0};
Point(2) = { 25, -100, 0, lc0};
Point(3) = { 25,  100, 0, lc0};
Point(4) = {-25,  100, 0, lc0};

Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};
Line Loop(1) = {1, 2, 3, 4};

//-----------------------------------------------------
// Kreiszentrum
//-----------------------------------------------------
Point(5) = {0, 0, 0, lc1};

//-----------------------------------------------------
// Innerer Kreis (r = 2)
//-----------------------------------------------------
Point(6) = { 2, 0, 0, lc1};
Point(7) = { 0, 2, 0, lc1};
Point(8) = {-2, 0, 0, lc1};
Point(9) = { 0,-2, 0, lc1};

Circle(5) = {6, 5, 7};
Circle(6) = {7, 5, 8};
Circle(7) = {8, 5, 9};
Circle(8) = {9, 5, 6};
Line Loop(2) = {5, 6, 7, 8};
Plane Surface(1) = {2};   // Innerer Kreis = eigene Fläche

//-----------------------------------------------------
// Äußerer Kreis (r = 3)
//-----------------------------------------------------
Point(10) = { 3, 0, 0, lc2};
Point(11) = { 0, 3, 0, lc2};
Point(12) = {-3, 0, 0, lc2};
Point(13) = { 0,-3, 0, lc2};

Circle(9)  = {10, 5, 11};
Circle(10) = {11, 5, 12};
Circle(11) = {12, 5, 13};
Circle(12) = {13, 5, 10};
Line Loop(3) = {9, 10, 11, 12};

//-----------------------------------------------------
// Ringfläche zwischen r=2 und r=3
//-----------------------------------------------------
Plane Surface(2) = {3, 2}; // Außenkreis minus Innenkreis

//-----------------------------------------------------
// Äußere Domäne (Rechteck minus äußerer Kreis)
//-----------------------------------------------------
Plane Surface(3) = {1, 3};

//-----------------------------------------------------
// Physikalische Gruppen (Materialzonen)
//-----------------------------------------------------
Physical Surface("InnerCircle") = {1};
Physical Surface("Ring")        = {2};
Physical Surface("OuterDomain") = {3};

// Ränder, wählbar über ihren Namen (createProcess(..., boundary="right"))
Physical Curve("bottom", 101) = {1};
Physical Curve("right", 102) = {2};
Physical Curve("top", 103) = {3};
Physical Curve("left", 104) = {4};

//-----------------------------------------------------
// Mesh-Einstellungen
//-----------------------------------------------------
//Mesh.CharacteristicLengthMax = lc0;
//Mesh.CharacteristicLengthMin = lc1;
Mesh 2;
