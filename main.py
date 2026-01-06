import numpy as np


class Diffusion:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02):
        """
        Инициализируем параметры диффузии.
        Используем линейное расписание для beta, как в классической статье DDPM.
        """
        self.T = num_timesteps
        
        # Векторизированная генерация расписания
        self.betas = np.linspace(beta_start, beta_end, num_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        
        # Предварительный расчет коэффициентов для q_sample (прямой проход)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        
        # Коэффициенты для p_sample (обратный проход)
        # Это дисперсия апостериорного распределения q(x_{t-1}|x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
    def extract(self, a, t, x_shape):
        """
        Вспомогательный метод для извлечения констант по индексу t 
        с правильным шейпом для бродкастинга.
        """
        batch_size = t.shape[0]
        out = a[t]
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise=None):
        """
        Прямой процесс диффузии: q(x_t | x_0).
        Зашумляем данные до шага t за одну операцию.
        """
        if noise is None:
            noise = np.random.randn(*x_start.shape)
            
        sqrt_alpha_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        
        return sqrt_alpha_t * x_start + sqrt_one_minus_alpha_t * noise

    def p_sample(self, model, x, t, t_index):
        """
        Один шаг сэмплирования: p_theta(x_{t-1} | x_t).
        """
        # Коэффициенты, которые нужны именно сейчас
        # beta_t и sqrt(1 - alpha_cumprod_t)
        betas_t = self.extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = 1.0 / np.sqrt(self.extract(self.alphas, t, x.shape))
        
        # 1. Предсказание шума моделью
        # model_mean = (1/sqrt(alpha)) * (x - (beta / sqrt(1-alpha_bar)) * epsilon)
        pred_noise = model(x, t)
        
        model_mean = sqrt_recip_alphas_t * (
            x - (betas_t * pred_noise) / sqrt_one_minus_alphas_cumprod_t
        )
        
        # 2. Добавляем шум (дисперсию), если мы не на последнем шаге
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self.extract(self.posterior_variance, t, x.shape)
            noise = np.random.randn(*x.shape)
            return model_mean + np.sqrt(posterior_variance_t) * noise

    def sample(self, model, image_size, batch_size=16):
        """
        Полный цикл генерации от чистого шума.
        """
        # Начинаем с N(0, I)
        img = np.random.randn(batch_size, *image_size)
        
        # Идем в обратном порядке от T-1 до 0
        for i in reversed(range(0, self.T)):
            # Создаем тензор времени для батча (все элементы батча на одном шаге времени)
            t = np.full((batch_size,), i, dtype=np.int64)
            img = self.p_sample(model, img, t, i)
            
        return img


def dummy_model(x, t):
    # Возвращаем случайный шум для имитации, так как весов нет
    # В реальности тут forward pass нейросети
    return np.random.randn(*x.shape) * 0.1

# Инициализация
df = Diffusion(num_timesteps=100)
batch_size = 4
img_dim = (32, 32) # Условно картинка 32x32

# Демонстрация прямого процесса
x0 = np.random.randn(batch_size, *img_dim) # Исходные "данные"
t = np.full((batch_size,), 50) # Зашумляем до 50 шага
x_50 = df.q_sample(x0, t)

print(f"Shape x0: {x0.shape}")
print(f"Shape x_50: {x_50.shape}")
print(f"Mean x0: {x0.mean():.4f}, Std x0: {x0.std():.4f}")
print(f"Mean x50: {x_50.mean():.4f}, Std x50: {x_50.std():.4f} (ближе к 0/1)")

# Демонстрация обратного процесса (генерация)
generated_imgs = df.sample(dummy_model, img_dim, batch_size=2)
print(f"Generated shape: {generated_imgs.shape}")