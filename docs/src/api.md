# Reference

The functions are not exported. Import them from their module, e.g. `import SFEM.Domains: tsolve!`.

## Meshes

```@docs
SFEM.MeshReader.GmshMesh
SFEM.MeshReader.cornerMesh
SFEM.Setup.nodesAt
```

## Materials and loads

```@docs
SFEM.Elements.porousMedium
SFEM.Elements.MatPars
SFEM.Elements.bodyforceM
SFEM.Elements.bodyforceT
SFEM.Elements.bodyforceH
SFEM.Elements.gravityH
```

## Processes

```@docs
SFEM.Setup.createStates
SFEM.Setup.createProcess
SFEM.Setup.ndofs
```

## Solution

```@docs
SFEM.Domains.Domain
SFEM.Domains.equilibrium!
SFEM.Domains.tsolve!
```
