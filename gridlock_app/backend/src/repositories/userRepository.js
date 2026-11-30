import { db } from '../config/postgres.js';

export class UserRepository {
  static async findByEmail(email) {
    return await db.fetchOne('SELECT * FROM users WHERE email = $1', [email]);
  }

  static async findIdByEmail(email) {
    return await db.fetchOne('SELECT id FROM users WHERE email = $1', [email]);
  }

  static async findById(id) {
    return await db.fetchOne(
      'SELECT id, name, email, role, created_at FROM users WHERE id = $1',
      [id]
    );
  }

  static async create({ name, email, passwordHash, role }) {
    return await db.fetchOne(
      'INSERT INTO users (name, email, password_hash, role) VALUES ($1, $2, $3, $4) RETURNING id, name, email, role, created_at',
      [name, email, passwordHash, role]
    );
  }

  static async listAll() {
    return await db.fetchAll(
      'SELECT id, name, email, role, created_at FROM users ORDER BY created_at DESC'
    );
  }

  static async updateRole(userId, newRole) {
    return await db.fetchOne(
      'UPDATE users SET role = $1 WHERE id = $2 RETURNING id, name, email, role, created_at',
      [newRole, userId]
    );
  }
}
