"""The problems on Pinocchio's Python API (the `pin` wheel), CPU double.

Pinocchio's bindings hold the GIL, so Python threads do not run its algorithms in parallel; its
parallel API (`abaInParallel` on a `ModelPool`) covers forward dynamics only. So sim runs every
step's dynamics through abaInParallel on `threads` threads, the controller and the fixed-base
integration in NumPy, and the other problems loop over the robots in Python on one thread:
sim_dr (one model per robot), sim_contacts (constraintDynamics with the same contacts and
Baumgarte velocity term as Articulus's), trajopt_fd (computeABADerivatives) and trajopt_id
(computeRNEADerivatives). No autodiff, so no bptt or ik (D7).

Pinocchio's layout: q = [p, qx qy qz qw, joints], v = [v, omega, joints] in the base frame (the
canonical v with its base halves swapped), joints in Pinocchio's own order (by name).
"""

from __future__ import annotations

import numpy as np

from . import spec

PROBLEMS = ("sim", "sim_dr", "sim_contacts", "trajopt_fd", "trajopt_id")


class Layout:
    """Pinocchio's model of a problem and the conversions to and from the canonical layout."""

    def __init__(self, problem, model_name):
        import articulus
        import pinocchio as pin
        self.pin = pin
        self.floating = spec.floating_base(problem, model_name)
        self.info = spec.model_info(articulus, model_name, self.floating)
        urdf = str(spec.URDFS[model_name])
        self.model = (pin.buildModelFromUrdf(urdf, pin.JointModelFreeFlyer()) if self.floating
                      else pin.buildModelFromUrdf(urdf))
        if (self.model.nq, self.model.nv) != (self.info.nq, self.info.nv):
            raise RuntimeError(f"{model_name}: Pinocchio dimensions differ from Articulus's")
        names = list(self.model.names)[2 if self.floating else 1:]
        perm = spec.joint_order(self.info, names)
        jq, jv = self.info.jq, self.info.jv
        # index[i] = the canonical coordinate of Pinocchio's coordinate i.
        self.q_index = np.r_[[4, 5, 6, 1, 2, 3, 0] if self.floating else [], jq + perm].astype(int)
        self.v_index = np.r_[[3, 4, 5, 0, 1, 2] if self.floating else [], jv + perm].astype(int)
        self.joint_index = perm

    def q_in(self, q):
        return np.ascontiguousarray(q[..., self.q_index])

    def v_in(self, v):
        return np.ascontiguousarray(v[..., self.v_index])

    def joints_in(self, x):
        return np.ascontiguousarray(x[..., self.joint_index])

    def q_out(self, q):
        out = np.empty_like(q)
        out[..., self.q_index] = q
        return out

    def v_out(self, v):
        out = np.empty_like(v)
        out[..., self.v_index] = v
        return out

    def matrix_out(self, m):
        index = np.argsort(self.v_index)
        return m[..., index, :][..., :, index]


def _named(name):
    return type("Lib", (), {"name": name})


class _Problem:
    mode = "compute"

    def __init__(self, problem, model_name, robots, threads, inputs):
        self.layout = Layout(problem, model_name)
        self.pin, self.model = self.layout.pin, self.layout.model
        self.robots, self.threads = robots, threads
        self.lib = _named("Pinocchio")


class Simulation(_Problem):
    """sim: abaInParallel over the batch every step ((nv, batch) column arrays); sim_dr: one
    model per robot, looped. Fixed base: q_next = q + dt v_next."""

    def __init__(self, problem, model_name, robots, threads, inputs, info):
        super().__init__(problem, model_name, robots, threads, inputs)
        L, pin = self.layout, self.pin
        self.q0, self.v0 = L.q_in(inputs.q), L.v_in(inputs.v)
        self.target = L.joints_in(inputs.q_target)
        self.kp, self.kd = L.joints_in(info.kp), L.joints_in(info.kd)
        if inputs.scale is None:
            self.pool = pin.ModelPool(self.model, max(threads, 1))
            self.models = None
        else:
            if threads > 1:
                raise NotImplementedError("Pinocchio's parallel ABA shares one model per thread")
            self.pool = None
            # Articulus's scale is per body (its bodies 1.., fixed links merged, as Pinocchio
            # merges them into its joints' inertias): Pinocchio's joint j carries the body of
            # the same joint name.
            import articulus
            body_model = spec.load_articulus(articulus, model_name, False)
            body_of = {body_model.joint_name(body): body
                       for body in range(1, body_model.num_bodies)}
            columns = [body_of[self.model.names[j]] - 1 for j in range(1, self.model.njoints)]
            self.models = []
            for robot in range(robots):
                model = self.model.copy()
                for joint, column in zip(range(1, model.njoints), columns):
                    s = inputs.scale[robot, column]
                    inertia = model.inertias[joint]
                    model.inertias[joint] = pin.Inertia(s * inertia.mass, inertia.lever,
                                                        s * inertia.inertia)
                self.models.append(model)
            self.data = self.model.createData()

    def run(self):
        pin = self.pin
        q, v = self.q0.copy(), self.v0.copy()
        tau = np.empty_like(v)
        if self.models is None:
            a = np.zeros((self.model.nv, self.robots), order="F")
            for _ in range(spec.SIM_STEPS):
                np.subtract(self.target, q, out=tau)
                tau *= self.kp
                tau -= self.kd * v
                pin.abaInParallel(self.threads, self.pool, q.T, v.T, tau.T, a)
                v += spec.DT * a.T
                q += spec.DT * v
            return q, v
        data = self.data
        for _ in range(spec.SIM_STEPS):
            np.subtract(self.target, q, out=tau)
            tau *= self.kp
            tau -= self.kd * v
            for r in range(self.robots):
                v[r] += spec.DT * pin.aba(self.models[r], data, q[r], v[r], tau[r])
            q += spec.DT * v
        return q, v

    def outputs(self, result):
        q, v = result
        return {"q": self.layout.q_out(q), "v": self.layout.v_out(v)}


class ContactSimulation(_Problem):
    """sim_contacts: constraintDynamics per robot (the contacts' Baumgarte velocity term Kd, no
    position term), then integrate, looped on one thread."""

    def __init__(self, problem, model_name, robots, threads, inputs, info):
        if threads > 1:
            raise NotImplementedError("Pinocchio has no parallel constrained dynamics")
        super().__init__(problem, model_name, robots, threads, inputs)
        L, pin, model = self.layout, self.pin, self.model
        self.q0, self.v0 = L.q_in(inputs.q), L.v_in(inputs.v)
        self.target = L.joints_in(inputs.q_target)
        self.kp, self.kd = L.joints_in(info.kp), L.joints_in(info.kd)
        kind = (pin.ContactType.CONTACT_3D if spec.CONTACT_KIND[model_name] == "point"
                else pin.ContactType.CONTACT_6D)
        self.contacts = pin.StdVec_RigidConstraintModel()
        for site in spec.CONTACT_SITES[model_name]:
            body, placement = spec.site_placement(model_name, site)
            frame = model.frames[model.getFrameId(body)]
            offset = pin.SE3(placement[:3, :3], placement[:3, 3])
            contact = pin.RigidConstraintModel(kind, model, frame.parentJoint,
                                               frame.placement * offset,
                                               pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            contact.setBaumgarteCorrectorParameters(
                pin.BaumgarteCorrectorParameters(0.0, spec.CONTACT_KD))
            self.contacts.append(contact)
        self.data = model.createData()
        self.contact_datas = pin.StdVec_RigidConstraintData()
        for contact in self.contacts:
            self.contact_datas.append(contact.createData())
        pin.initConstraintDynamics(model, self.data, self.contacts, self.contact_datas)
        # Use Pinocchio's faster recursive proximal-ABA solver (lcaba) on CONTACT_6D (G1, Talos);
        # keep exact direct constraintDynamics on CONTACT_3D (Go2) because Pinocchio 4.1's lcaba
        # omits contact_velocity_error in its CONTACT_3D branch (dropping Baumgarte Kd).
        self.use_lcaba = (kind == pin.ContactType.CONTACT_6D)
        if self.use_lcaba:
            pin.computeJointMinimalOrdering(model, self.data, self.contacts)
            self.settings = pin.ProximalSettings(1e-10, 1e-6, 50)
            self._contact_jids = tuple(c.joint1_id for c in self.contacts)
            self._zero_motion = pin.Motion.Zero()
        else:
            # mu = 0: one exact solve (the contacts are independent).
            self.settings = pin.ProximalSettings(1e-12, 0.0, 1)

    def run(self):
        pin, model, data = self.pin, self.model, self.data
        q, v = self.q0.copy(), self.v0.copy()
        tau = np.zeros_like(v)
        forces = np.zeros((self.robots, sum(c.residualSize() for c in self.contacts)))
        last_step = spec.SIM_STEPS - 1
        solve = pin.lcaba if self.use_lcaba else pin.constraintDynamics
        if self.use_lcaba:
            jids, zero, oa = self._contact_jids, self._zero_motion, data.oa
        for step in range(spec.SIM_STEPS):
            tau[:, 6:] = self.kp * (self.target - q[:, 7:]) - self.kd * v[:, 6:]
            for r in range(self.robots):
                if self.use_lcaba:
                    # Pinocchio 4.1 lcaba reads data.oa[joint1_id] without resetting it between
                    # calls (stale acceleration from the previous step diverges).
                    for jid in jids:
                        oa[jid] = zero
                a = solve(model, data, q[r], v[r], tau[r], self.contacts,
                          self.contact_datas, self.settings)
                v[r] += spec.DT * a
                q[r] = pin.integrate(model, q[r], spec.DT * v[r])
                if step == last_step:
                    if self.use_lcaba:
                        off = 0
                        for cd in self.contact_datas:
                            rot = cd.oMc1.rotation
                            forces[r, off:off + 3] = -(rot @ cd.contact_force.linear)
                            forces[r, off + 3:off + 6] = -(rot @ cd.contact_force.angular)
                            off += 6
                    else:
                        forces[r] = data.lambda_c
        return q, v, forces

    def outputs(self, result):
        q, v, forces = result
        if self.contacts[0].residualSize() == 6:
            # Pinocchio's 6D contact forces are [force, torque], Articulus's [torque, force].
            forces = forces.reshape(self.robots, -1, 2, 3)[:, :, ::-1].reshape(self.robots, -1)
        return {"q": self.layout.q_out(q), "v": self.layout.v_out(v), "lambda": forces}


class Trajopt(_Problem):
    """trajopt_fd: computeABADerivatives (a, da/dq, da/dv, M^-1); trajopt_id:
    computeRNEADerivatives (tau, dtau/dq, dtau/dv, M); a loop over the knots, copying each
    robot's results out of Pinocchio's data."""

    def __init__(self, problem, model_name, robots, threads, inputs):
        if threads > 1:
            raise NotImplementedError("Pinocchio has no parallel dynamics derivatives")
        super().__init__(problem, model_name, robots, threads, inputs)
        L = self.layout
        self.problem = problem
        self.q, self.v = L.q_in(inputs.q), L.v_in(inputs.v)
        self.x = L.v_in(inputs.tau if problem == "trajopt_fd" else inputs.a)
        self.data = self.model.createData()

    def run(self):
        pin, model, data = self.pin, self.model, self.data
        robots, nv = self.robots, model.nv
        x, dq, dv, dx = (np.empty((robots, nv)), np.empty((robots, nv, nv)),
                         np.empty((robots, nv, nv)), np.empty((robots, nv, nv)))
        if self.problem == "trajopt_fd":
            for r in range(robots):
                pin.computeABADerivatives(model, data, self.q[r], self.v[r], self.x[r])
                x[r], dq[r], dv[r], dx[r] = data.ddq, data.ddq_dq, data.ddq_dv, data.Minv
        else:
            for r in range(robots):
                pin.computeRNEADerivatives(model, data, self.q[r], self.v[r], self.x[r])
                x[r], dq[r], dv[r], dx[r] = data.tau, data.dtau_dq, data.dtau_dv, data.M
        return x, dq, dv, dx

    def outputs(self, result):
        x, dq, dv, dx = result
        # Pinocchio fills the upper triangles of M and M^-1.
        dx = np.triu(dx) + np.swapaxes(np.triu(dx, 1), 1, 2)
        L = self.layout
        return {"x": L.v_out(x), "dq": L.matrix_out(dq), "dv": L.matrix_out(dv),
                "dx": L.matrix_out(dx)}


def make(problem, model_name, robots, threads, inputs, info):
    if problem in ("trajopt_fd", "trajopt_id"):
        return Trajopt(problem, model_name, robots, threads, inputs)
    if problem == "sim_contacts":
        return ContactSimulation(problem, model_name, robots, threads, inputs, info)
    return Simulation(problem, model_name, robots, threads, inputs, info)
