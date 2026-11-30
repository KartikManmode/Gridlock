import express from 'express';
import { AuthService, UserRole } from '../services/authService.js';
import { requireAuth, requirePermission } from '../middleware/auth.js';

const router = express.Router();

router.post('/register', async (req, res) => {
  try {
    // Public registration always creates a citizen account to prevent privilege escalation
    const user = await AuthService.registerUser({
      ...req.body,
      role: UserRole.CITIZEN,
    });
    return res.status(201).json(user);
  } catch (err) {
    return res.status(400).json({ detail: err.message });
  }
});

router.post('/login', async (req, res) => {
  try {
    const data = await AuthService.loginUser(req.body);
    return res.json(data);
  } catch (err) {
    return res.status(401).json({ detail: err.message });
  }
});

router.get('/me', requireAuth, (req, res) => {
  return res.json(req.user);
});

router.get('/users', requireAuth, requirePermission('users:manage'), async (req, res) => {
  try {
    const users = await AuthService.listUsers();
    return res.json(users);
  } catch (err) {
    return res.status(500).json({ detail: err.message });
  }
});

router.patch('/users/:id/role', requireAuth, requirePermission('users:manage'), async (req, res) => {
  try {
    const userId = parseInt(req.params.id, 10);
    const { role } = req.body;
    const updated = await AuthService.updateUserRole(userId, role);
    return res.json(updated);
  } catch (err) {
    return res.status(400).json({ detail: err.message });
  }
});

export default router;
