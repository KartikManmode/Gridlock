import { AuthService } from '../services/authService.js';

export class AuthController {
  static async register(req, res, next) {
    try {
      const user = await AuthService.registerUser(req.body, req.user?.role);
      return res.status(201).json(user);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }

  static async login(req, res, next) {
    try {
      const data = await AuthService.loginUser(req.body);
      return res.json(data);
    } catch (err) {
      return res.status(err.status || 401).json({ detail: err.message });
    }
  }

  static async me(req, res) {
    if (!req.user) {
      return res.status(401).json({ detail: 'Missing or invalid Bearer token.' });
    }
    try {
      const session = await AuthService.getFreshSession(req.user.sub);
      return res.json(session);
    } catch (err) {
      return res.status(err.status || 401).json({ detail: err.message });
    }
  }

  static async listUsers(req, res, next) {
    try {
      const users = await AuthService.listUsers();
      return res.json(users);
    } catch (err) {
      return res.status(500).json({ detail: err.message });
    }
  }

  static async updateUserRole(req, res, next) {
    try {
      const userId = parseInt(req.params.id, 10);
      const { role } = req.body;
      const updated = await AuthService.updateUserRole(userId, role);
      return res.json(updated);
    } catch (err) {
      return res.status(400).json({ detail: err.message });
    }
  }
}
