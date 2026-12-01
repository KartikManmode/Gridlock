import crypto from 'crypto';
import jwt from 'jsonwebtoken';
import { config } from '../config/env.js';
import { UserRepository } from '../repositories/userRepository.js';

export const UserRole = {
  ADMIN: 'admin',
  OPERATOR: 'operator',
  CITIZEN: 'citizen',
};

export const ROLE_PERMISSIONS = {
  [UserRole.ADMIN]: [
    'users:manage',
    'zones:manage',
    'sensors:stream',
    'forecast:read',
    'forecast:generate',
    'incidents:report',
    'dispatch:manage',
    'analytics:read',
    'admin:all',
  ],
  [UserRole.OPERATOR]: [
    'zones:read',
    'sensors:stream',
    'forecast:read',
    'forecast:generate',
    'incidents:report',
    'dispatch:manage',
    'analytics:read',
  ],
  [UserRole.CITIZEN]: [
    'forecast:read',
    'incidents:report',
    'analytics:read',
  ],
};

export class AuthService {
  static hashPassword(password, salt = null) {
    const useSalt = salt || crypto.randomBytes(16).toString('hex');
    const derived = crypto
      .pbkdf2Sync(password, useSalt, 100000, 32, 'sha256')
      .toString('hex');
    return `${useSalt}:${derived}`;
  }

  static verifyPassword(password, storedHash) {
    if (!storedHash) return false;
    // Support both new "salt:hash" format and legacy global-salt hashes
    if (storedHash.includes(':')) {
      const parts = storedHash.split(':');
      const salt = parts[0];
      const hash = parts[1];
      if (!salt || !hash || parts.length !== 2) return false;
      const computed = crypto
        .pbkdf2Sync(password, salt, 100000, 32, 'sha256')
        .toString('hex');
      if (computed.length !== hash.length) return false;
      return crypto.timingSafeEqual(Buffer.from(computed), Buffer.from(hash));
    }
    const legacyComputed = crypto
      .pbkdf2Sync(password, config.SALT, 100000, 32, 'sha256')
      .toString('hex');
    if (legacyComputed.length !== storedHash.length) return false;
    return crypto.timingSafeEqual(Buffer.from(legacyComputed), Buffer.from(storedHash));
  }

  static generateToken(userId, role, email) {
    return jwt.sign(
      {
        sub: userId,
        role,
        email,
      },
      config.JWT_SECRET,
      { expiresIn: '24h' }
    );
  }

  static verifyToken(token) {
    try {
      return jwt.verify(token, config.JWT_SECRET);
    } catch {
      return null;
    }
  }

  static async registerUser({ name, email, password, role = UserRole.CITIZEN }, requestUserRole = null) {
    const existing = await UserRepository.findIdByEmail(email);
    if (existing) {
      throw new Error(`Email ${email} is already registered.`);
    }

    // Public registration always creates a citizen account to prevent privilege escalation
    let assignedRole = UserRole.CITIZEN;
    if (role && Object.values(UserRole).includes(role)) {
      if (role === UserRole.ADMIN || role === UserRole.OPERATOR) {
        if (requestUserRole === UserRole.ADMIN) {
          assignedRole = role;
        } else {
          assignedRole = UserRole.CITIZEN;
        }
      } else {
        assignedRole = role;
      }
    }

    const passwordHash = AuthService.hashPassword(password);
    const inserted = await UserRepository.create({
      name,
      email,
      passwordHash,
      role: assignedRole,
    });

    return inserted;
  }

  static async loginUser({ email, password }) {
    const user = await UserRepository.findByEmail(email);
    if (!user || !AuthService.verifyPassword(password, user.password_hash)) {
      const err = new Error('Invalid email or password.');
      err.status = 401;
      throw err;
    }

    const token = AuthService.generateToken(user.id, user.role, user.email);
    const permissions = ROLE_PERMISSIONS[user.role] || [];

    return {
      access_token: token,
      token_type: 'bearer',
      role: user.role,
      permissions,
      user: {
        id: user.id,
        name: user.name,
        email: user.email,
        role: user.role,
      },
    };
  }

  static async getFreshSession(userId) {
    const user = await UserRepository.findById(userId);
    if (!user) {
      const err = new Error('User account not found.');
      err.status = 401;
      throw err;
    }
    const token = AuthService.generateToken(user.id, user.role, user.email);
    const permissions = ROLE_PERMISSIONS[user.role] || [];
    return {
      sub: user.id,
      role: user.role,
      email: user.email,
      permissions,
      access_token: token,
      user: {
        id: user.id,
        name: user.name,
        email: user.email,
        role: user.role,
      },
    };
  }

  static async listUsers() {
    return await UserRepository.listAll();
  }

  static async updateUserRole(userId, newRole) {
    if (!Object.values(UserRole).includes(newRole)) {
      throw new Error(
        `Invalid role '${newRole}'. Must be one of: ${Object.values(UserRole).join(', ')}`
      );
    }
    const updated = await UserRepository.updateRole(userId, newRole);
    if (!updated) {
      throw new Error(`User with ID ${userId} not found.`);
    }
    return updated;
  }

  static checkPermission(token, requiredPermission) {
    const payload = AuthService.verifyToken(token);
    if (!payload) {
      const err = new Error('Unauthorized or invalid token.');
      err.status = 401;
      throw err;
    }
    const perms = ROLE_PERMISSIONS[payload.role] || [];
    if (!perms.includes(requiredPermission) && !perms.includes('admin:all')) {
      const err = new Error(`Forbidden: missing required permission '${requiredPermission}'.`);
      err.status = 403;
      throw err;
    }
    return payload;
  }
}
