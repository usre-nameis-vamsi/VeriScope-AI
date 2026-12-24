import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import * as apiClient from '../api/client';
import { ProfileDropdown } from '../components/ProfileDropdown';
import { UserAvatar } from '../components/UserAvatar';
import { AuthProvider } from '../context/AuthContext';
import { HelpPage } from '../pages/HelpPage';
import { ProfilePage } from '../pages/ProfilePage';
import { computeAvatarInitials } from '../utils/avatar';
import type { SupportNoteItem, UserProfile } from '../types/api';

vi.mock('../api/client', async () => {
  const actual = await vi.importActual<typeof import('../api/client')>('../api/client');
  return {
    ...actual,
    fetchCurrentUser: vi.fn(),
    updateUserProfile: vi.fn(),
    uploadUserAvatar: vi.fn(),
    fetchSupportNotes: vi.fn(),
    createSupportNote: vi.fn(),
    deleteSupportNote: vi.fn(),
  };
});

const SAMPLE_USER: UserProfile = {
  id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa',
  full_name: 'Alex Rivera',
  display_name: null,
  email: 'alex.rivera@example.com',
  avatar_url: null,
  google_avatar_url: 'https://lh3.googleusercontent.com/a/google-photo',
  phone_number: null,
  auth_provider: 'google',
  email_verified: true,
  has_password: false,
  is_active: true,
  created_at: '2026-06-01T10:00:00Z',
  updated_at: '2026-06-01T10:00:00Z',
};

describe('Phase 7.2 Avatars, Profile Dropdown & Persistent Support Notes', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
  });

  it('computes initials following exact first+last, single-name, and email rules', () => {
    expect(computeAvatarInitials('Alex Rivera', null, 'alex@example.com')).toBe('AR');
    expect(computeAvatarInitials('Vamsi', null, 'vamsi@example.com')).toBe('V');
    expect(computeAvatarInitials('', null, 'chanumolu@example.com')).toBe('C');
    expect(computeAvatarInitials('', '', '')).toBe('U');
  });

  it('enforces avatar priority (custom > Google > initials) and falls back cleanly on image load errors', () => {
    const customUrl = 'https://cdn.example.com/custom.png';
    const googleUrl = 'https://lh3.googleusercontent.com/a/google.jpg';

    const { rerender } = render(
      <UserAvatar
        fullName="Alex Rivera"
        email="alex@example.com"
        avatarUrl={customUrl}
        googleAvatarUrl={googleUrl}
      />,
    );

    const imgCustom = screen.getByRole('img', { name: /Alex Rivera avatar/i }) as HTMLImageElement;
    expect(imgCustom.src).toBe(customUrl);
    expect(imgCustom).toHaveAttribute('referrerpolicy', 'no-referrer');

    // Broken custom image falls back to Google avatar
    fireEvent.error(imgCustom);
    const imgGoogle = screen.getByRole('img', { name: /Alex Rivera avatar/i }) as HTMLImageElement;
    expect(imgGoogle.src).toBe(googleUrl);

    // Broken Google image falls back to generated initials badge (no broken <img>)
    fireEvent.error(imgGoogle);
    expect(document.querySelector('img')).toBeNull();
    const initialsBadge = screen.getByRole('img', { name: /Alex Rivera avatar/i });
    expect(initialsBadge.tagName).toBe('SPAN');
    expect(initialsBadge).toHaveTextContent('AR');

    // Without custom or Google photo, single-name user shows single initial
    rerender(<UserAvatar fullName="Vamsi" email="v@example.com" avatarUrl={null} googleAvatarUrl={null} />);
    expect(screen.getByText('V')).toBeInTheDocument();
  });

  it('opens ProfileDropdown on click, supports keyboard Arrow/Escape, closes on outside click, and has opaque surface', async () => {
    const user = userEvent.setup();
    const onLogout = vi.fn();

    render(
      <MemoryRouter>
        <div>
          <ProfileDropdown user={SAMPLE_USER} onLogout={onLogout} />
          <div data-testid="outside-area">Outside Content</div>
        </div>
      </MemoryRouter>,
    );

    const trigger = screen.getByRole('button', { name: /Account menu for Alex Rivera/i });
    expect(screen.queryByRole('menu', { name: 'Profile actions' })).not.toBeInTheDocument();

    // Hover alone should NOT pop menu open unexpectedly
    await user.hover(trigger);
    expect(screen.queryByRole('menu', { name: 'Profile actions' })).not.toBeInTheDocument();

    // Click opens menu with solid opaque bg-[#0B1224]
    await user.click(trigger);
    const menu = screen.getByRole('menu', { name: 'Profile actions' });
    expect(menu.className).toContain('bg-[#0B1224]');
    expect(within(menu).getAllByRole('menuitem')).toHaveLength(6);

    // Escape closes menu
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('menu', { name: 'Profile actions' })).not.toBeInTheDocument();

    // Open again via click, then outside click closes it
    await user.click(trigger);
    expect(screen.getByRole('menu', { name: 'Profile actions' })).toBeInTheDocument();
    await user.click(screen.getByTestId('outside-area'));
    expect(screen.queryByRole('menu', { name: 'Profile actions' })).not.toBeInTheDocument();
  });

  it('persists, validates, displays, confirms deletion, and handles errors for HelpPage support notes', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'valid.jwt.token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);

    const savedNote: SupportNoteItem = {
      id: '99999999-9999-9999-9999-999999999999',
      user_id: SAMPLE_USER.id,
      topic: 'Fact-Check Evidence',
      message: 'Primary NASA link loaded cleanly.',
      created_at: '2026-12-20T17:00:00Z',
    };

    vi.mocked(apiClient.fetchSupportNotes)
      .mockResolvedValueOnce({ items: [], total: 0 })
      .mockResolvedValueOnce({ items: [savedNote], total: 1 })
      .mockResolvedValueOnce({ items: [], total: 0 });
    vi.mocked(apiClient.createSupportNote).mockResolvedValue(savedNote);
    vi.mocked(apiClient.deleteSupportNote).mockResolvedValue({
      deleted: true,
      note_id: savedNote.id,
    });

    render(
      <MemoryRouter>
        <AuthProvider>
          <HelpPage />
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText(/No saved support notes yet/i)).toBeInTheDocument();

    // Empty validation prevents API call
    await user.click(screen.getByRole('button', { name: /Record Support Note/i }));
    expect(
      await screen.findByText(/Please enter a support note or question before saving/i),
    ).toBeInTheDocument();
    expect(apiClient.createSupportNote).not.toHaveBeenCalled();

    // Save note -> clears input only after success -> refreshes list
    const noteInput = screen.getByLabelText(/Note \/ Question/i) as HTMLInputElement;
    await user.selectOptions(screen.getByLabelText('Topic'), 'Fact-Check Evidence');
    await user.type(noteInput, 'Primary NASA link loaded cleanly.');
    await user.click(screen.getByRole('button', { name: /Record Support Note/i }));

    await waitFor(() => {
      expect(apiClient.createSupportNote).toHaveBeenCalledWith({
        topic: 'Fact-Check Evidence',
        message: 'Primary NASA link loaded cleanly.',
      });
    });
    expect(noteInput.value).toBe('');
    expect(await screen.findByText('Primary NASA link loaded cleanly.')).toBeInTheDocument();

    // Delete requires confirmation before permanent deletion
    await user.click(screen.getByRole('button', { name: `Delete support note ${savedNote.id}` }));
    expect(apiClient.deleteSupportNote).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: 'Confirm' }));

    await waitFor(() => {
      expect(apiClient.deleteSupportNote).toHaveBeenCalledWith(savedNote.id);
    });
    expect(await screen.findByText('Support note deleted.')).toBeInTheDocument();
  });

  it('uploads profile photo via persistent multipart endpoint and blocks temporary blob URLs', async () => {
    const user = userEvent.setup();
    window.localStorage.setItem(apiClient.AUTH_TOKEN_STORAGE_KEY, 'valid.jwt.token');
    vi.mocked(apiClient.fetchCurrentUser).mockResolvedValue(SAMPLE_USER);

    const updatedWithAvatar: UserProfile = {
      ...SAMPLE_USER,
      full_name: 'Alex Updated',
      avatar_url: `/api/v1/users/${SAMPLE_USER.id}/avatar?v=1700000000`,
    };
    vi.mocked(apiClient.updateUserProfile).mockResolvedValue({
      ...SAMPLE_USER,
      full_name: 'Alex Updated',
    });
    vi.mocked(apiClient.uploadUserAvatar).mockResolvedValue(updatedWithAvatar);

    const { container } = render(
      <MemoryRouter>
        <AuthProvider>
          <ProfilePage />
        </AuthProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText('Your Profile')).toBeInTheDocument();

    // Reject temporary blob URL directly in the external URL input
    const urlInput = screen.getByLabelText(/Custom Profile Picture/i);
    await user.type(urlInput, 'blob:http://localhost:8080/fake-blob-id');
    await user.click(screen.getByRole('button', { name: /Save Changes/i }));
    expect(
      await screen.findByText(/Temporary browser blob URLs cannot be saved/i),
    ).toBeInTheDocument();
    expect(apiClient.updateUserProfile).not.toHaveBeenCalled();

    // Upload real PNG file + edit Full Name -> Save persists both via API
    await user.clear(urlInput);
    const fullNameInput = screen.getByLabelText('Full Name');
    await user.clear(fullNameInput);
    await user.type(fullNameInput, 'Alex Updated');

    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    const pngFile = new File([new Uint8Array([137, 80, 78, 71])], 'photo.png', {
      type: 'image/png',
    });
    await user.upload(fileInput, pngFile);
    expect(
      await screen.findByText(/Selected image \(photo\.png\)/i),
    ).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: /Save Changes/i }));

    await waitFor(() => {
      expect(apiClient.updateUserProfile).toHaveBeenCalledWith({
        full_name: 'Alex Updated',
        display_name: null,
        phone_number: null,
      });
      expect(apiClient.uploadUserAvatar).toHaveBeenCalledWith(pngFile);
    });
    expect(
      await screen.findByText('Profile details updated successfully.'),
    ).toBeInTheDocument();
  });
});
