function hand_kinematics()
L = [0.045 0.030 0.022];
fingers = 3;
nsteps = 200;
t = linspace(0, 1, nsteps);
q0 = deg2rad([5 5 5]);
qf = deg2rad([70 60 45]);
traj = zeros(nsteps, 3);
for k = 1:nsteps
    s = 10*t(k)^3 - 15*t(k)^4 + 6*t(k)^5;
    traj(k, :) = q0 + s*(qf - q0);
end
tips = zeros(nsteps, 2, fingers);
for f = 1:fingers
    base = [(f-2)*0.025, 0];
    for k = 1:nsteps
        tips(k, :, f) = fk(traj(k, :), L) + base;
    end
end
qrec = zeros(nsteps, 3, fingers);
for f = 1:fingers
    base = [(f-2)*0.025, 0];
    guess = q0;
    for k = 1:nsteps
        target = squeeze(tips(k, :, f)) - base;
        guess = ik(target, L, guess);
        qrec(k, :, f) = guess;
    end
end
maxerr = 0;
for f = 1:fingers
    base = [(f-2)*0.025, 0];
    for k = 1:nsteps
        p = fk(squeeze(qrec(k, :, f)), L) + base;
        maxerr = max(maxerr, norm(p - squeeze(tips(k, :, f))));
    end
end
fprintf('max IK fingertip position error: %.3e m\n', maxerr);
dt = 1/nsteps;
vel = diff(traj)/dt;
acc = diff(vel)/dt;
fprintf('peak joint velocity: %.2f rad/s, peak acceleration: %.2f rad/s^2\n', max(abs(vel(:))), max(abs(acc(:))));
pwm = round(500 + (2000/pi)*min(max(traj, 0), pi));
fprintf('PWM range (us): %d to %d\n', min(pwm(:)), max(pwm(:)));
x = tips(:, 1, 2);
y = tips(:, 2, 2);
fprintf('middle finger tip travel: %.4f m\n', sum(sqrt(diff(x).^2 + diff(y).^2)));
end

function p = fk(q, L)
a1 = q(1);
a2 = a1 + q(2);
a3 = a2 + q(3);
p = [L(1)*sin(a1) + L(2)*sin(a2) + L(3)*sin(a3), L(1)*cos(a1) + L(2)*cos(a2) + L(3)*cos(a3)];
end

function J = jac(q, L)
a1 = q(1);
a2 = a1 + q(2);
a3 = a2 + q(3);
J = zeros(2, 3);
J(1, 1) = L(1)*cos(a1) + L(2)*cos(a2) + L(3)*cos(a3);
J(1, 2) = L(2)*cos(a2) + L(3)*cos(a3);
J(1, 3) = L(3)*cos(a3);
J(2, 1) = -L(1)*sin(a1) - L(2)*sin(a2) - L(3)*sin(a3);
J(2, 2) = -L(2)*sin(a2) - L(3)*sin(a3);
J(2, 3) = -L(3)*sin(a3);
end

function q = ik(target, L, q)
lambda = 1e-4;
for it = 1:100
    e = target(:) - fk(q, L)(:);
    if norm(e) < 1e-10
        break
    end
    J = jac(q, L);
    q = q + (J'/(J*J' + lambda*eye(2))*e)';
    q = min(max(q, 0), pi/2);
end
end