// Copyright 2026 The Matrix.org Foundation C.I.C.
// Copyright 2026 Logan Devine
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Support for MSC4441: Encrypted User Profile Annotations via Account Data.
//!
//! This module provides a high-level API for attaching personal notes to user
//! profiles, stored as global account data (and optionally encrypted using
//! an Account Data Key in SSSS).
//!
//! # Example
//!
//! ```no_run
//! # use matrix_sdk::Client;
//! # use ruma::user_id;
//! # use url::Url;
//! # async {
//! # let client = Client::new(Url::parse("http://example.com")?).await?;
//! let pa = client.profile_annotations();
//!
//! // Store a plaintext note.
//! pa.set_plaintext(user_id!("@alice:example.com"), "My friend Alice").await?;
//!
//! // Read it back (no decryption key needed for plaintext).
//! if let Some(note) = pa.get(user_id!("@alice:example.com"), None).await? {
//!     println!("Note: {note}");
//! }
//!
//! // Store an encrypted note (requires an open SecretStore).
//! let secret_store = client
//!     .encryption()
//!     .secret_storage()
//!     .open_secret_store("my passphrase")
//!     .await?;
//! pa.set_encrypted(
//!     user_id!("@bob:example.com"),
//!     "secret note",
//!     &secret_store,
//! )
//! .await?;
//!
//! if let Some(note) =
//!     pa.get(user_id!("@bob:example.com"), Some(&secret_store)).await?
//! {
//!     println!("Decrypted note: {note}");
//! }
//! # anyhow::Ok(())
//! # };
//! ```

use std::collections::BTreeMap;

use matrix_sdk_base::crypto::secret_storage::{
    AesHmacSha2EncryptedData, MacError, decrypt_aes_hmac_sha2, encrypt_aes_hmac_sha2,
};
use rand::{Rng, rng};
use ruma::{
    OwnedUserId, UserId,
    events::{
        AnyGlobalAccountDataEventContent, GlobalAccountDataEventType, secret::request::SecretName,
    },
    serde::Raw,
};
use serde::{Deserialize, Serialize};
use serde_json::value::to_raw_value;
use thiserror::Error;

use crate::{Client, Error, encryption::secret_storage::SecretStore};

/// MSC4441 unstable profile_data event type
pub const EVENT_TYPE: &str = "dev.zirco.msc4441.profile_annotations";

/// ADK SSSS key name/identifier
pub const ADK_SECRET_NAME: &str = "dev.zirco.msc4441.account_data.key";

/// A single representation in the `m.text` portion of a profile annotation.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct TextRepresentation {
    /// The text body of this annotation.
    pub body: String,
    /// The MIME type of `body`, or `text/plain` if unspecified.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mimetype: Option<String>,
}

impl TextRepresentation {
    /// Convenience constructor for a plain-text representation.
    pub fn plain(body: impl Into<String>) -> Self {
        Self { body: body.into(), mimetype: None }
    }
}

/// A plaintext annotation per MSC4441.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PlaintextAnnotation {
    /// The annotation's text content.
    #[serde(rename = "m.text")]
    pub text: Vec<TextRepresentation>,
}

impl PlaintextAnnotation {
    /// Create an annotation given a plaintext body
    pub fn new(body: impl Into<String>) -> Self {
        Self { text: vec![TextRepresentation::plain(body)] }
    }

    /// Return the body of the first available plain-text representation, or
    /// [`None`].
    pub fn plain_text_body(&self) -> Option<&str> {
        self.text
            .iter()
            .find(|r| r.mimetype.as_deref().map_or(true, |m| m == "text/plain"))
            .map(|r| r.body.as_str())
    }
}

/// An encrypted annotation per MSC4441.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EncryptedAnnotation {
    /// The AES-HMAC-SHA2 payload containing the [`PlaintextAnnotation`] payload
    pub encrypted: AesHmacSha2EncryptedData,
}

/// A user annotation, either plaintext or encrypted.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum UserAnnotation {
    /// An unencrypted annotation.
    Plaintext(PlaintextAnnotation),
    /// An encrypted annotation.
    Encrypted(EncryptedAnnotation),
}

/// Errors returned by [`ProfileAnnotations`] methods.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ProfileAnnotationsError {
    /// A general Matrix SDK error.
    #[error(transparent)]
    Sdk(#[from] Error),

    /// JSON serialization/deserialization failure.
    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// The annotation is encrypted but no `SecretStore` was provided to open it
    #[error("The annotation for this user is encrypted; provide a SecretStore to decrypt it")]
    EncryptedWithoutSecretStore,

    /// The ADK is invalid.
    #[error("Failed to decode the Account Data Key")]
    InvalidAdk,

    /// The annotation is invalid (MacError)
    #[error("Annotation decryption failed: authentication tag mismatch")]
    Decryption(#[from] MacError),

    /// An error occurred during SSSS.
    #[error(transparent)]
    SecretStorage(#[from] crate::encryption::secret_storage::SecretStorageError),
}

/// Manager for user profile annotations (MSC4441).
#[derive(Clone, Debug)]
pub struct ProfileAnnotations {
    client: Client,
}

impl ProfileAnnotations {
    pub(crate) fn new(client: Client) -> Self {
        Self { client }
    }

    /// Fetch the raw annotations, or an empty map.
    async fn fetch_map(
        &self,
    ) -> Result<BTreeMap<OwnedUserId, UserAnnotation>, ProfileAnnotationsError> {
        let event_type = GlobalAccountDataEventType::from(EVENT_TYPE.to_owned());

        let Some(raw) = self.client.account().fetch_account_data(event_type).await? else {
            return Ok(BTreeMap::new());
        };

        Ok(raw
            .deserialize_as_unchecked::<BTreeMap<OwnedUserId, UserAnnotation>>()
            .unwrap_or_default())
    }

    /// Store a raw map in account_data.
    async fn store_map(
        &self,
        map: &BTreeMap<OwnedUserId, UserAnnotation>,
    ) -> Result<(), ProfileAnnotationsError> {
        let event_type = GlobalAccountDataEventType::from(EVENT_TYPE.to_owned());
        let raw_content: Raw<AnyGlobalAccountDataEventContent> = Raw::from_json(to_raw_value(map)?);
        self.client.account().set_account_data_raw(event_type, raw_content).await?;
        Ok(())
    }

    /// Obtain an ADK by fetching from SSSS or generating+persisting a new one.
    async fn get_or_create_adk(
        &self,
        secret_store: &SecretStore,
    ) -> Result<[u8; 32], ProfileAnnotationsError> {
        let secret_name = SecretName::from(ADK_SECRET_NAME);

        if let Some(adk_b64) = secret_store.get_secret(secret_name.clone()).await? {
            Self::decode_adk(&adk_b64)
        } else {
            // No ADK exists, generate and persist a new one.
            let mut adk = [0u8; 32];
            rng().fill_bytes(&mut adk);
            let adk_b64 =
                ruma::serde::Base64::<ruma::serde::base64::Standard>::new(adk.to_vec()).to_string();
            secret_store.put_secret(secret_name, &adk_b64).await?;

            Ok(adk)
        }
    }

    /// Decode a base64-encoded ADK string into a 32-byte array.
    fn decode_adk(b64: &str) -> Result<[u8; 32], ProfileAnnotationsError> {
        let bytes: Vec<u8> = ruma::serde::Base64::<ruma::serde::base64::Standard>::parse(b64)
            .map_err(|_| ProfileAnnotationsError::InvalidAdk)?
            .into_inner();
        if bytes.len() != 32 {
            return Err(ProfileAnnotationsError::InvalidAdk);
        }
        let mut key = [0u8; 32];
        key.copy_from_slice(&bytes);
        Ok(key)
    }

    /// HKDF info string for encrypting annotations for a given user_id.
    fn hkdf_info(user_id: &UserId) -> String {
        format!("{EVENT_TYPE}/{user_id}")
    }

    /// Get the text annotation for `user_id`.
    ///
    /// - If none exists, returns `Ok(None)`.
    /// - If the annotation is plaintext, its body is returned directly.
    /// - If the annotation is encrypted and `secret_store` is `Some`, the
    ///   annotation is decrypted and its body is returned.
    /// - If the annotation is encrypted and `secret_store` is `None`, returns
    ///   [`ProfileAnnotationsError::EncryptedWithoutSecretStore`].
    pub async fn get(
        &self,
        user_id: &UserId,
        secret_store: Option<&SecretStore>,
    ) -> Result<Option<String>, ProfileAnnotationsError> {
        let map = self.fetch_map().await?;

        let Some(annotation) = map.get(user_id) else {
            return Ok(None);
        };

        match annotation {
            UserAnnotation::Plaintext(plain) => Ok(plain.plain_text_body().map(ToOwned::to_owned)),
            UserAnnotation::Encrypted(enc) => {
                let Some(store) = secret_store else {
                    return Err(ProfileAnnotationsError::EncryptedWithoutSecretStore);
                };
                let adk = self.get_or_create_adk(store).await?;
                let info = Self::hkdf_info(user_id);
                let plaintext = decrypt_aes_hmac_sha2(&adk, &enc.encrypted, &info)?;
                let inner: PlaintextAnnotation = serde_json::from_slice(&plaintext)?;
                Ok(inner.plain_text_body().map(ToOwned::to_owned))
            }
        }
    }

    /// Store/replace a plaintext annotation for `user_id`.
    pub async fn set_plaintext(
        &self,
        user_id: &UserId,
        text: &str,
    ) -> Result<(), ProfileAnnotationsError> {
        // block until the lock is available
        let _guard = self.client.locks().profile_annotations_lock.lock().await;

        let mut map = self.fetch_map().await?;
        map.insert(user_id.to_owned(), UserAnnotation::Plaintext(PlaintextAnnotation::new(text)));
        self.store_map(&map).await
    }

    /// Store/replace an encrypted annotation for `user_id`.
    ///
    /// If no ADK is stored in SSSS, a new one will be generated automatically.
    pub async fn set_encrypted(
        &self,
        user_id: &UserId,
        text: &str,
        secret_store: &SecretStore,
    ) -> Result<(), ProfileAnnotationsError> {
        // block until the lock is available
        let _guard = self.client.locks().profile_annotations_lock.lock().await;

        let adk = self.get_or_create_adk(secret_store).await?;
        let info = Self::hkdf_info(user_id);

        // Encrypt the canonical JSON of the plaintext annotation.
        let inner = PlaintextAnnotation::new(text);
        let plaintext_json = serde_json::to_vec(&inner)?;
        let encrypted_data = encrypt_aes_hmac_sha2(&adk, plaintext_json, &info);

        let mut map = self.fetch_map().await?;
        map.insert(
            user_id.to_owned(),
            UserAnnotation::Encrypted(EncryptedAnnotation { encrypted: encrypted_data }),
        );
        self.store_map(&map).await
    }

    /// Remove the annotation for `user_id`, if one exists.
    pub async fn remove(&self, user_id: &UserId) -> Result<(), ProfileAnnotationsError> {
        // block until the lock is available
        let _guard = self.client.locks().profile_annotations_lock.lock().await;

        let mut map = self.fetch_map().await?;
        if map.remove(user_id).is_some() {
            self.store_map(&map).await?;
        }
        Ok(())
    }
}
