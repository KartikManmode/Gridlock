import { useState } from 'react';
import { X, Shield, UserCheck, Users, LogIn, UserPlus, LogOut, Sparkles } from 'lucide-react';
import { loginUser, registerUser } from '../services/api';

const DEMO_ACCOUNTS = [
  {
    role: 'citizen',
    label: 'Citizen',
    desc: 'Live heatmap, route congestion & chokepoint reporting',
    email: 'citizen@gridlock.city',
    password: 'Citizen@123',
    badgeClass: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20',
  },
  {
    role: 'operator',
    label: 'Operator',
    desc: 'Incident triage, officer dispatch & ML expert breakdown',
    email: 'operator@gridlock.city',
    password: 'Operator@123',
    badgeClass: 'border-sky-500/40 bg-sky-500/10 text-sky-300 hover:bg-sky-500/20',
  },
  {
    role: 'admin',
    label: 'Admin',
    desc: 'Full control: zone creation, user roles & system health',
    email: 'admin@gridlock.city',
    password: 'Admin@123',
    badgeClass: 'border-amber-500/40 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20',
  },
];

export const AuthModal = ({ isOpen, onClose, currentUser, onAuthSuccess, onLogout }) => {
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  if (!isOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      if (mode === 'register') {
        await registerUser(name, email, password);
        const session = await loginUser(email, password);
        onAuthSuccess({ ...session.user, isDemo: false });
      } else {
        const session = await loginUser(email, password);
        onAuthSuccess({ ...session.user, isDemo: false });
      }
      onClose();
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleQuickDemo = async (demo) => {
    setError('');
    setLoading(true);
    try {
      // Try real backend login first
      const session = await loginUser(demo.email, demo.password);
      onAuthSuccess({ ...session.user, isDemo: false });
      onClose();
    } catch {
      // Fallback to local demo session if backend is offline or demo user isn't seeded
      onAuthSuccess({
        id: demo.role === 'admin' ? 1 : demo.role === 'operator' ? 2 : 3,
        name: `${demo.label} (Demo)`,
        email: demo.email,
        role: demo.role,
        isDemo: true,
      });
      onClose();
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm p-4">
      <div className="w-full max-w-md rounded-2xl bg-slate-900 border border-slate-700 shadow-2xl p-6 text-slate-100">
        {/* Header */}
        <div className="flex items-center justify-between pb-4 border-b border-slate-800">
          <div className="flex items-center space-x-2.5">
            <div className="p-2 rounded-lg bg-sky-500/10 border border-sky-500/30 text-sky-400">
              <Shield className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-bold text-base text-white">Gridlock Access & Roles</h3>
              <p className="text-xs text-slate-400">
                {currentUser
                  ? `Signed in as ${currentUser.name} (${currentUser.role})`
                  : 'Sign in or switch demo persona'}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Quick Persona Switch */}
        <div className="mt-4">
          <div className="flex items-center space-x-1.5 text-[11px] font-semibold text-slate-400 uppercase tracking-wider mb-2">
            <Sparkles className="w-3.5 h-3.5 text-amber-400" />
            <span>Quick Persona Switch</span>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {DEMO_ACCOUNTS.map((demo) => {
              const Icon = demo.role === 'admin' ? Shield : demo.role === 'operator' ? UserCheck : Users;
              const isActive = currentUser?.role === demo.role;
              return (
                <button
                  key={demo.role}
                  type="button"
                  disabled={loading}
                  onClick={() => handleQuickDemo(demo)}
                  className={`p-2.5 rounded-xl border text-left transition-all cursor-pointer ${demo.badgeClass} ${
                    isActive ? 'ring-2 ring-white/40' : ''
                  }`}
                >
                  <div className="flex items-center space-x-1.5 font-bold text-xs">
                    <Icon className="w-3.5 h-3.5" />
                    <span>{demo.label}</span>
                  </div>
                  <p className="text-[10px] opacity-80 mt-1 leading-tight">{demo.desc}</p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Divider */}
        <div className="flex items-center my-4">
          <div className="flex-1 h-px bg-slate-800" />
          <span className="px-2.5 text-[10px] uppercase tracking-wider text-slate-500 font-semibold">
            Or Account Credentials
          </span>
          <div className="flex-1 h-px bg-slate-800" />
        </div>

        {/* Mode Tabs */}
        <div className="flex bg-slate-950 p-1 rounded-xl border border-slate-800 text-xs mb-3">
          <button
            type="button"
            onClick={() => { setMode('login'); setError(''); }}
            className={`flex-1 py-1.5 rounded-lg font-semibold flex items-center justify-center space-x-1.5 transition-all ${
              mode === 'login' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <LogIn className="w-3.5 h-3.5" />
            <span>Sign In</span>
          </button>
          <button
            type="button"
            onClick={() => { setMode('register'); setError(''); }}
            className={`flex-1 py-1.5 rounded-lg font-semibold flex items-center justify-center space-x-1.5 transition-all ${
              mode === 'register' ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <UserPlus className="w-3.5 h-3.5" />
            <span>Register (Citizen)</span>
          </button>
        </div>

        {error && (
          <div className="mb-3 px-3 py-2 rounded-xl bg-rose-500/10 border border-rose-500/40 text-rose-300 text-xs">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-3 text-xs">
          {mode === 'register' && (
            <div>
              <label className="block font-semibold text-slate-300 mb-1">Full Name</label>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Aarav Sharma"
                className="w-full bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-slate-200 focus:outline-none focus:border-sky-500"
              />
            </div>
          )}

          <div>
            <label className="block font-semibold text-slate-300 mb-1">Email</label>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="operator@gridlock.city"
              className="w-full bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-slate-200 focus:outline-none focus:border-sky-500"
            />
          </div>

          <div>
            <label className="block font-semibold text-slate-300 mb-1">Password</label>
            <input
              type="password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              className="w-full bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-slate-200 focus:outline-none focus:border-sky-500"
            />
          </div>

          <div className="flex items-center space-x-2 pt-1">
            <button
              type="submit"
              disabled={loading}
              className="flex-1 py-2.5 rounded-xl bg-sky-600 hover:bg-sky-500 text-white font-semibold transition-all cursor-pointer disabled:opacity-50"
            >
              {loading ? 'Authenticating...' : mode === 'register' ? 'Create Citizen Account' : 'Sign In'}
            </button>
            {currentUser && (
              <button
                type="button"
                onClick={() => { onLogout(); onClose(); }}
                title="Sign Out (Revert to Citizen)"
                className="px-3 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 flex items-center space-x-1 cursor-pointer"
              >
                <LogOut className="w-4 h-4" />
                <span>Sign Out</span>
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
};
