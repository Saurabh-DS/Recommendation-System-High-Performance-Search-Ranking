"""
Two-Tower Neural Network Model for Deep Retrieval.

Architecture:
    User Tower: user_id embedding + age + gender + device + persona -> MLP -> User Embedding (D=64)
    Item Tower: item_id embedding + category + price + avg_rating -> MLP -> Item Embedding (D=64)
    Score = dot_product(User Embedding, Item Embedding)
    Loss = Binary Cross-Entropy
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    """
    Processes user features into a dense embedding vector.
    Combines learned embeddings for categorical features with 
    normalized continuous features via an MLP.
    """
    def __init__(self, num_users, num_genders, num_devices, num_personas,
                 user_embed_dim=32, cat_embed_dim=8, hidden_dim=128, output_dim=64):
        super().__init__()
        # Embedding layers for categorical features
        self.user_embedding = nn.Embedding(num_users, user_embed_dim, padding_idx=0)
        self.gender_embedding = nn.Embedding(num_genders, cat_embed_dim, padding_idx=0)
        self.device_embedding = nn.Embedding(num_devices, cat_embed_dim, padding_idx=0)
        self.persona_embedding = nn.Embedding(num_personas, cat_embed_dim, padding_idx=0)

        # Input dimension: user_embed + gender + device + persona + age (1 continuous)
        mlp_input_dim = user_embed_dim + 3 * cat_embed_dim + 1

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, user_id, age, gender, device, persona):
        u_emb = self.user_embedding(user_id)
        g_emb = self.gender_embedding(gender)
        d_emb = self.device_embedding(device)
        p_emb = self.persona_embedding(persona)

        # age is already [batch_size] float, unsqueeze to [batch_size, 1]
        age = age.unsqueeze(-1)

        x = torch.cat([u_emb, g_emb, d_emb, p_emb, age], dim=-1)
        return self.mlp(x)


class ItemTower(nn.Module):
    """
    Processes item features into a dense embedding vector.
    """
    def __init__(self, num_items, num_categories,
                 item_embed_dim=32, cat_embed_dim=8, hidden_dim=128, output_dim=64):
        super().__init__()
        # Embedding layers
        self.item_embedding = nn.Embedding(num_items, item_embed_dim, padding_idx=0)
        self.category_embedding = nn.Embedding(num_categories, cat_embed_dim, padding_idx=0)

        # Input dimension: item_embed + category + price (1) + rating (1)
        mlp_input_dim = item_embed_dim + cat_embed_dim + 2

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, item_id, category, price, rating):
        i_emb = self.item_embedding(item_id)
        c_emb = self.category_embedding(category)

        # price and rating are [batch_size] floats, unsqueeze
        price = price.unsqueeze(-1)
        rating = rating.unsqueeze(-1)

        x = torch.cat([i_emb, c_emb, price, rating], dim=-1)
        return self.mlp(x)


class TwoTowerModel(nn.Module):
    """
    Complete Two-Tower model.
    Computes the dot product between User and Item tower outputs
    and applies sigmoid to produce a probability score.
    """
    def __init__(self, user_tower: UserTower, item_tower: ItemTower):
        super().__init__()
        self.user_tower = user_tower
        self.item_tower = item_tower

    def forward(self, user_features: dict, item_features: dict):
        # User tower forward pass
        user_emb = self.user_tower(
            user_features['user_id'],
            user_features['age'],
            user_features['gender'],
            user_features['device'],
            user_features['persona'],
        )

        # Item tower forward pass
        item_emb = self.item_tower(
            item_features['item_id'],
            item_features['category'],
            item_features['price'],
            item_features['rating'],
        )

        # L2 normalize embeddings for stable dot-product similarity
        user_emb = F.normalize(user_emb, p=2, dim=-1)
        item_emb = F.normalize(item_emb, p=2, dim=-1)

        # Dot product -> scalar score per sample
        score = (user_emb * item_emb).sum(dim=-1)

        return score, user_emb, item_emb

    def get_user_embedding(self, user_features: dict):
        """Extract user embedding only (for pre-computation)."""
        user_emb = self.user_tower(
            user_features['user_id'],
            user_features['age'],
            user_features['gender'],
            user_features['device'],
            user_features['persona'],
        )
        return F.normalize(user_emb, p=2, dim=-1)

    def get_item_embedding(self, item_features: dict):
        """Extract item embedding only (for pre-computation and FAISS indexing)."""
        item_emb = self.item_tower(
            item_features['item_id'],
            item_features['category'],
            item_features['price'],
            item_features['rating'],
        )
        return F.normalize(item_emb, p=2, dim=-1)
