"""Procedural OpenUSD scene. Import only AFTER SimulationApp has started.

The carriage is a dynamic rigid body driven along a world-anchored prismatic
joint. A revolute motor drives a rigid cylindrical brush contact proxy. Neither
body is moved by teleporting its pose during a run.
"""
import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema


class SolarCleanScene:
    def __init__(self, stage, config, blocked=False):
        self.stage, self.config = stage, config
        self.dust_tiles = []
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        stage.SetTimeCodesPerSecond(1 / config.dt)
        scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
        physx.CreateTimeStepsPerSecondAttr(round(1 / config.dt))
        physx.CreateEnableGPUDynamicsAttr(False)
        physx.CreateEnableCCDAttr(True)
        physx.CreateBroadphaseTypeAttr("MBP")
        physx.CreateSolverTypeAttr("TGS")
        self._environment(blocked)
        self._robot()

    def _cube(self, path, position, scale, color, collider=False):
        cube = UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*position))
        cube.AddScaleOp().Set(Gf.Vec3f(*scale))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collider:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube

    def _environment(self, blocked):
        length = self.config.length_m
        self._cube("/World/Ground", (length / 2, 0, -0.08), (length + 5, 7, 0.16), (0.10, 0.13, 0.16), True)
        self._cube("/World/PanelFrame", (length / 2, 0, 0.72), (length + 0.12, 1.76, 0.12), (0.47, 0.53, 0.59), True)
        glass = self._cube("/World/PanelGlass", (length / 2, 0, 0.79), (length, 1.6, 0.02), (0.025, 0.12, 0.23), True)
        self._physics_material(glass.GetPrim(), "/World/Materials/Glass", 0.25, 0.2)
        for y in (-0.94, 0.94):
            name = "Left" if y < 0 else "Right"
            self._cube("/World/Rail" + name, (length / 2, y, 0.88), (length + 0.8, 0.055, 0.10), (0.33, 0.40, 0.46), True)
        for i in range(len(self.config.dust_profile) + 1):
            self._cube(f"/World/Grid/Z{i}", (i * self.config.zone_length_m, 0, 0.802), (0.012, 1.6, 0.002), (0.38, 0.55, 0.69))
        for j in range(1, 8):
            self._cube(f"/World/Grid/Y{j}", (length / 2, -0.8 + j * 0.2, 0.802), (length, 0.008, 0.002), (0.17, 0.35, 0.51))
        # Thin color overlays show the zone-average dust proxy, without colliders.
        for i, dust in enumerate(self.config.dust_profile):
            tile = self._cube(f"/World/Dust/Zone{i+1}", ((i + 0.5) * self.config.zone_length_m, 0, 0.804),
                              (self.config.zone_length_m - 0.025, 1.57, 0.002), self.dust_color(dust))
            self.dust_tiles.append(tile)
        for i, x in enumerate((0.35, max(0.65, length - 0.35))):
            for j, y in enumerate((-0.65, 0.65)):
                self._cube(f"/World/Legs/Leg{i}{j}", (x, y, 0.32), (0.10, 0.10, 0.64), (0.28, 0.32, 0.38), True)
        if blocked:
            self._cube("/World/Obstacle", (min(2.5, length / 2), 0, 1.07), (0.14, 1.8, 0.56), (0.90, 0.19, 0.12), True)
        sun = UsdLux.DistantLight.Define(self.stage, "/World/Sun")
        sun.CreateIntensityAttr(2200)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(315, 0, 25))
        sky = UsdLux.DomeLight.Define(self.stage, "/World/Sky")
        sky.CreateIntensityAttr(700)
        sky.CreateColorAttr(Gf.Vec3f(0.65, 0.78, 1.0))
        camera = UsdGeom.Camera.Define(self.stage, "/World/Camera")
        eye, target = Gf.Vec3d(length * 0.72, -6.5, 5.5), Gf.Vec3d(length / 2, 0, 0.7)
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
        camera.CreateFocalLengthAttr(32.0)

    def _body(self, path, position, mass):
        body = UsdGeom.Xform.Define(self.stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(*position))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
        p = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
        p.CreateSolverPositionIterationCountAttr(16)
        p.CreateSolverVelocityIterationCountAttr(8)
        p.CreateEnableCCDAttr(True)
        return body

    def _robot(self):
        self.carriage = self._body("/World/Carriage", (0, 0, 1.08), 6.0)
        self._cube("/World/Carriage/Chassis", (0, 0, 0), (0.36, 1.86, 0.16), (0.04, 0.68, 0.60), True)
        self._cube("/World/Carriage/Battery", (0, 0, 0.13), (0.29, 0.48, 0.10), (0.08, 0.12, 0.18))
        self._cube("/World/Carriage/StatusLight", (0, -0.35, 0.10), (0.16, 0.10, 0.04), (0.55, 0.95, 0.16))
        for i, x in enumerate((-0.12, 0.12)):
            for j, y in enumerate((-0.94, 0.94)):
                wheel = UsdGeom.Cylinder.Define(self.stage, f"/World/Carriage/GuideWheel{i}{j}")
                wheel.CreateAxisAttr("Y")
                wheel.CreateRadiusAttr(0.05)
                wheel.CreateHeightAttr(0.08)
                wheel.AddTranslateOp().Set(Gf.Vec3d(x, y, -0.10))
                wheel.CreateDisplayColorAttr([Gf.Vec3f(0.09, 0.11, 0.13)])
        self.brush = self._body("/World/Brush", (0, 0, 0.90), 0.4)
        cylinder = UsdGeom.Cylinder.Define(self.stage, "/World/Brush/Roller")
        cylinder.CreateAxisAttr("Y")
        cylinder.CreateRadiusAttr(0.1)
        cylinder.CreateHeightAttr(1.64)
        cylinder.CreateDisplayColorAttr([Gf.Vec3f(0.96, 0.64, 0.12)])
        UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
        self._physics_material(cylinder.GetPrim(), "/World/Materials/Brush", 0.4, 0.3)
        # Visual ribs make brush rotation visible; only the cylinder collides.
        for i in range(10):
            a = i * 2 * math.pi / 10
            rib = self._cube(f"/World/Brush/Rib{i}", (0.099 * math.cos(a), 0, 0.099 * math.sin(a)),
                             (0.015, 1.66, 0.015), (0.20, 0.15, 0.06))
            rib.AddRotateYOp().Set(-a * 180 / math.pi)
        rail = UsdPhysics.PrismaticJoint.Define(self.stage, "/World/Joints/RailJoint")
        rail.CreateBody1Rel().SetTargets([Sdf.Path("/World/Carriage")])
        rail.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 1.08))
        rail.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        rail.CreateAxisAttr("X")
        rail.CreateLowerLimitAttr(0.0)
        rail.CreateUpperLimitAttr(self.config.length_m)
        self.rail_drive = self._drive(rail, "linear", 100.0, 1000.0)
        joint = UsdPhysics.RevoluteJoint.Define(self.stage, "/World/Joints/BrushJoint")
        joint.CreateBody0Rel().SetTargets([Sdf.Path("/World/Carriage")])
        joint.CreateBody1Rel().SetTargets([Sdf.Path("/World/Brush")])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, -0.18))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateAxisAttr("Y")
        joint.CreateCollisionEnabledAttr(False)
        self.brush_drive = self._drive(joint, "angular", 2.0, 0.15)

    def _physics_material(self, prim, path, static_friction, dynamic_friction):
        material = UsdShade.Material.Define(self.stage, path)
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(static_friction)
        physics.CreateDynamicFrictionAttr(dynamic_friction)
        physics.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

    @staticmethod
    def _drive(joint, kind, max_force, damping):
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), kind)
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(damping)
        drive.CreateMaxForceAttr(max_force)
        drive.CreateTargetVelocityAttr(0.0)
        return drive

    def apply_command(self, command):
        self.rail_drive.GetTargetVelocityAttr().Set(command.speed_mps)
        # USD angular target velocity is degrees/second, so rpm * 6.
        self.brush_drive.GetTargetVelocityAttr().Set(command.brush_percent / 100 * self.config.max_brush_rpm * 6)

    def measured_x(self):
        # Fabric is disabled by the launcher, so PhysX writes poses to USD.
        transform = self.carriage.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return float(transform.ExtractTranslation()[0])

    @staticmethod
    def dust_color(dust):
        amount = min(1.0, max(0.0, dust / 100))
        clean, dirty = (0.025, 0.12, 0.23), (0.67, 0.49, 0.26)
        return tuple(c + amount * (d - c) for c, d in zip(clean, dirty))

    def update_dust(self, remaining):
        for tile, dust in zip(self.dust_tiles, remaining):
            tile.GetDisplayColorAttr().Set([Gf.Vec3f(*self.dust_color(dust))])

    def export(self, path):
        self.stage.Export(str(path))
