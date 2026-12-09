# BlendBake for Blender

BlendBake bakes a tangent-space normal map from one or more high-poly meshes onto a low-poly mesh in Blender 5.0 or later.

## Install

Download `BlendBake-1.7.1.zip` from [Releases](../../releases/latest). In Blender, open Preferences > Get Extensions, then choose Install from Disk from the top-right menu and select the ZIP.

## Use

1. Open the BlendBake tab in the 3D Viewport sidebar. Assign the low-poly object and the high-poly sources.
2. Choose a resolution, an output folder, and the cage settings. Click **Bake Normal Map** to export the PNG and connect it to the low-poly material.
3. Click **Preview Normal Texture** to display the baked RGB texture on the low-poly object. Click it again to return to the original material.
