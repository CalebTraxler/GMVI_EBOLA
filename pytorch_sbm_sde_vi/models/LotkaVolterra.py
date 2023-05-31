class LotkaVolterra:
    def __init__(T, dt, state_dim, obs_dim):
        pass

    def sde_model(x, theta):
        # x.shape == (batch_size, T, state_dim)
        u, v = x.split(1, dim=-1) # (batch_size, T)
        alpha = torch.stack((theta1 * u - theta2 * u * v, theta2*u*v - theta3*v), dim=-1)
        beta = torch.stack((torch.stack((theta1*u + theta2*u*v, -theta2*u*v), dim=-1),
                            torch.stack((-theta2*u*v, theta3*v + theta2*u*v), dim=-1)), dim=-2)

        loc = x[:, :-1, :] + alpha * self.dt
        cov = beta * self.dt
        p_x = D.multivariate_normal.MultivariateNormal(loc=loc, covariance_matrix=cov)

        # Compute log p(x|theta) = log p(x_1:T|x0, theta) + log p(x0|theta)
        ll = p_x.log_prob(x[:, 1:, :]).sum(-1)   # log p(x_1:T|x0, theta)
        ll += self.p_x0.log_prob(x[:, 0, :])     # log p(x0|theta)

        return ll

    def obs_model():
        pass

    def init_post():
        pass